"""사람 검수 60곳 + 150곳에서 확인한 기준을 갈변 라벨에 반영하고 다시 채점한다.

    .venv/bin/python scripts/109_reviewed_labels_v11.py               → manifests/kimchi_v11/browning_reviewed.csv · reports/06_browning/reviewed_score.csv
    .venv/bin/python scripts/109_reviewed_labels_v11.py sample        → data/review_v11_150/index.html (회사 사진이 들어 있어 Git 에 올리지 않는다)
    .venv/bin/python scripts/109_reviewed_labels_v11.py check 받은파일.csv
    .venv/bin/python scripts/109_reviewed_labels_v11.py source        → 최종 모델이 찾은 갈변을 라벨을 단 쪽 · 크기별로 나눔. reports/06_browning/reviewed_by_source.csv (CPU 로 됨)
검수 결과(scripts/108): AI 가 "애매"로 뺀 15곳 중 13곳, AI 만 갈변이라고 한 15곳 중 13곳이 갈변이었다. 그래서
  ① 사람이 단 라벨(5명 다수결 + 원래 라벨)은 갈변  ② AI 의 "갈변"과 "애매"도 갈변  ③ 5명 중 3명 이상이나 검수에서 "아님"이라고 한 곳은 뺀다.
무작위 150곳 검수: 141곳이 갈변(94%, 95% 구간 90 ~ 98%)이라 더 늘리지 않았다. 아니라고 한 9곳은 ③ 으로 뺀다.
고르는 규칙(결과를 보기 전에 정함): 1장 약 2초를 지키도록 갈변 전담 6개 이하 중에서 이 라벨의 Val mAP50-95 가 가장 높은 조합. 표시 기준은 Val F1 이 가장 높은 값.
AI 라벨이 대부분이고 후보 자리도 모델이 찾은 것이라 점수가 후할 수 있다. 원래 사람 라벨 점수와 함께 적는다.
"""
import csv
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
argv, sys.argv = sys.argv, sys.argv[:1]


def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


OUT, KEY = ROOT / "manifests/kimchi_v11/browning_reviewed.csv", ("x1", "y1", "x2", "y2")


def save(f, rows):
    with open(f, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)


def labels(t):
    R, no = ROOT / "reports/06_browning", {}
    votes = [list(r.values())[1:] for r in t.rows("reports/06_browning/test_review_v10/answers.csv")]
    for r, v in zip(t.rows("reports/06_browning/test_review_v10/items.csv"), votes):
        if v.count("아님") >= 3:
            no.setdefault(r["stem"], []).append(t.xy(r))
    for f in ("review_v11", "review_v11_150"):
        ans = {r["no"]: r["answer"] for r in t.rows(f"reports/06_browning/{f}_answers.csv")}
        for r in t.rows(f"reports/06_browning/{f}_items.csv"):
            if ans[r["no"]] == "아님":
                no.setdefault(r["stem"], []).append(t.xy(r))
    ai, five, rows = t.rows("manifests/kimchi_v11/browning_labels.csv"), t.rows("manifests/kimchi_v11_draft/browning_labels.csv"), []
    for sp in ("val", "test"):
        for p in sorted((ROOT / f"data/yolo_v10/images/{sp}").glob("*.jpg")):
            v = [list(map(float, x.split())) for x in (ROOT / f"data/yolo_v10/labels/{sp}/{p.stem}.txt").read_text().splitlines() if x.startswith("5 ")]
            own = [[(x - w / 2) * 4848, (y - h / 2) * 2704, (x + w / 2) * 4848, (y + h / 2) * 2704] for _, x, y, w, h in v]
            mine, got = [r for r in ai if r["stem"] == p.stem], []
            src = [("사람", [t.xy(r) for r in five if sp == "test" and r["stem"] == p.stem and r["kind"] == "갈변"]), ("원래 라벨", own),
                   ("AI 갈변", [t.xy(r) for r in mine if r["label"] in ("갈변", "10px 미만")]), ("AI 애매", [t.xy(r) for r in mine if r["label"] == "애매"])]
            for name, B in src:
                for x in B:
                    hit = lambda Y: len(Y) and t.iou(t.arr([x]), t.arr(Y)).max() > .3  # noqa: B023, E731
                    if hit(got) or name != "사람" and hit(no.get(p.stem, [])):
                        continue
                    got.append(x)
                    rows.append({"split": sp, "stem": p.stem, **{k: round(z, 2) for k, z in zip(KEY, x)}, "source": name})
    save(OUT, rows)
    print({sp: dict(Counter(r["source"] for r in rows if r["split"] == sp)) for sp in ("val", "test")})
    return rows


def main():
    t = load("m101", "101_score_faint_v11.py")
    b, rows, out = t.b, labels(t), []
    rel = lambda a, c, src: [f"exp{a + i}_v11_{c}{src(i, n)}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]  # noqa: E731
    sets = {"ens_v10_2 (이전 최종)": t.m68.OLD, "clean 6": t.CLEAN, "faint 6": t.FAINT, "ens_v11_2 (최종)": rel(361, "relabel_from", lambda i, n: n[3:6]),
            "relabel 2차 6": rel(367, "relabel2_from", lambda i, n: 361 + i)}
    t.NEED[:] = list(dict.fromkeys(n for v in sets.values() for n in v))
    P = {sp: t.predict(sp) for sp in ("val", "test")}
    G = {sp: [t.arr([t.xy(r) for r in rows if r["split"] == sp and r["stem"] == k]) for k in P[sp][0]] for sp in P}

    def mark(Q, g, c):
        K = [(x[s >= c], s[s >= c]) for x, s in Q]
        tp = sum(int(h[:, 0].sum()) for h in b.hits(K, g))
        return tp, sum(len(x) for x, _ in K) - tp
    f1 = lambda tp, fp, n: 2 * tp / (tp + fp + n)  # noqa: E731
    for name, ms in sets.items():
        Q = {sp: b.fuse([P[sp][1][m] for m in ms], .7) for sp in P}
        n = {sp: sum(map(len, G[sp])) for sp in P}
        thr = max((.1, .15, .2, .25, .3, .35, .4, .5), key=lambda c: f1(*mark(Q["val"], G["val"], c), n["val"]))
        r = {"갈변 전담": name}
        for sp in P:
            a, (tp, fp) = b.ap(b.hits(Q[sp], G[sp]), Q[sp], G[sp]), mark(Q[sp], G[sp], thr)
            r.update({f"{sp} mAP50-95": round(float(a[0]), 4), f"{sp} mAP50": round(float(a[1]), 4), f"{sp} 찾음": f"{tp}/{n[sp]}", f"{sp} 틀린 표시": fp})
        out.append(r | {"표시 기준(Val)": thr})
        print(" | ".join(f"{k} {v}" for k, v in out[-1].items()), flush=True)
    print("고른 조합:", max(out, key=lambda r: r["val mAP50-95"])["갈변 전담"])
    save(ROOT / "reports/06_browning/reviewed_score.csv", out)


def sample(n=150):
    """AI 만 표시한 Test 라벨 733곳에서 무작위로 뽑는다. 전체 정확도를 추정하는 데 쓴다.
    개수: 95% 신뢰수준, 오차 ±5%p. 정확도가 90% 쯤이면 139곳, 87% 면 174곳(733곳 중에서는 141곳), 70% 면 323곳 → 150곳으로 시작하고 낮게 나오면 330곳으로 늘린다.
    늘려도 앞의 답은 그대로 쓴다 (같은 순서로 뽑는다)"""
    import cv2
    m, d = load("m108", "108_review_sample_v11.py"), ROOT / f"data/review_v11_{n}"
    rows = [r for r in m.rows(OUT) if r["split"] == "test" and r["source"].startswith("AI")]
    pick, cards = random.Random(109).sample(rows, n), []
    d.mkdir(parents=True, exist_ok=True)
    save(d / "key.csv", [{"no": i + 1, **r} for i, r in enumerate(pick)])
    for r in pick:
        x, im = [float(r[k]) for k in KEY], cv2.imread(str(ROOT / f"data/yolo_v10/images/test/{r['stem']}.jpg"))
        half = max(40, int(max(x[2] - x[0], x[3] - x[1])))
        cards.append([m.crop(im, x, half, 420), m.crop(im, x, max(300, 2 * half), 420)])
    page = (ROOT / "scripts/108_review_sample_v11.html").read_text(encoding="utf-8")
    for a, c in (("/*DATA*/[]", json.dumps(cards)), ('K="kimchi_v11_review"', 'K="kimchi_v11_review_100"'), ('"review_v11.csv"', f'"review_v11_{n}.csv"')):
        assert a in page
        page = page.replace(a, c)
    (d / "index.html").write_text(page, encoding="utf-8")
    print(d / "index.html", len(cards), "곳")


def check(f):
    m = load("m108", "108_review_sample_v11.py")
    ans, C = {r["no"]: r["answer"] for r in m.rows(f)}, {}
    for r in m.rows(ROOT / f"data/{re.search(r'review_v11_[0-9]+', str(f))[0]}/key.csv"):
        if ans.get(r["no"]):
            C.setdefault(r["source"], Counter())[ans[r["no"]]] += 1
    C["전체"] = sum(C.values(), Counter())
    for k, c in C.items():
        p, n = c["갈변"] / c.total(), c.total()
        e = 1.96 * np.sqrt(p * (1 - p) / n + 1 / n ** 2) if n else 0
        print(k, dict(c), f"갈변 비율 {p:.0%} (약 {max(0, p - e):.0%} ~ {min(1, p + e):.0%})")



def by_source(thr=0.2):
    """최종 모델(갈변 전담 6개, 확신도 0.2)이 찾은 곳을 라벨을 단 쪽과 크기로 나눈다. 모델을 고르는 데 쓰지 않는다"""
    m, out = load("m101", "101_score_faint_v11.py"), []
    names = [f"exp{361 + i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(m.CLEAN)]
    lab = list(csv.DictReader(open(OUT, encoding="utf-8-sig")))
    for sp in ("val", "test"):
        stems, P = m.predict(sp)
        rec = []
        for k, (p, c) in zip(stems, m.b.fuse([P[n] for n in names], 0.70)):
            g = [r for r in lab if r["split"] == sp and r["stem"] == k]
            box, c = np.asarray(p, float).reshape(-1, 4), np.asarray(c)
            o, used, best = np.argsort(-c), set(), np.zeros(len(g))
            xy = np.array([m.xy(r) for r in g], float).reshape(-1, 4)
            for i in o:                                  # 확신도 높은 표시부터 정답 하나에 하나씩 (IoU 0.5)
                lt, rb = np.maximum(box[i, :2], xy[:, :2]), np.minimum(box[i, 2:], xy[:, 2:])
                s = np.clip(rb - lt, 0, None).prod(1)
                v = s / ((box[i, 2:] - box[i, :2]).prod() + (xy[:, 2:] - xy[:, :2]).prod(1) - s + 1e-9)
                j = [(v[n], n) for n in range(len(g)) if n not in used and v[n] >= 0.5]
                if j:
                    used.add(max(j)[1])
                    best[max(j)[1]] = c[i]
            rec += [(r["source"] if r["source"].startswith("AI") else "사람", (b[2:] - b[:2]).max(), s) for r, b, s in zip(g, xy, best)]
        for who in ("사람", "AI 갈변", "AI 애매"):
            for lo, hi in ((0, 1e9), (0, 15), (15, 30), (30, 1e9)):
                s = np.array([x[2] for x in rec if x[0] == who and lo <= x[1] < hi])
                size = "전체" if (lo, hi) == (0, 1e9) else f"{lo}px 이상" if hi == 1e9 else f"{lo} ~ {hi}px"
                out.append({"나눔": sp, "라벨을 단 쪽": who, "긴 변": size, "갈변": len(s), "찾음": int((s >= thr).sum()),
                            "확신도 낮음": int(((s > 0) & (s < thr)).sum()), "표시 없음": int((s == 0).sum())})
    for r in out:
        print(*r.values(), sep=" | ")
    save(ROOT / "reports/06_browning/reviewed_by_source.csv", out)


if __name__ == "__main__":
    {"sample": lambda: sample(*map(int, argv[2:])), "check": lambda: check(argv[2]), "source": by_source}.get(argv[1] if argv[1:] else "", main)()
