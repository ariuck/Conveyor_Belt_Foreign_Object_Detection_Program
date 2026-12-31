"""이물 없는 정상 김치 조각을 만들어 모델이 잘못 울리는 비율을 잰다.

    .venv/bin/python scripts/132_normal_crops.py run            조각을 골라 모델 4개로 검사 → data/normal_crops/marks.csv
    .venv/bin/python scripts/132_normal_crops.py page           사람이 볼 화면 → data/normal_crops/index.html (회사 사진이라 Git 에 올리지 않는다)
    .venv/bin/python scripts/132_normal_crops.py score [받은파일.csv]   → reports/normal_crops.csv
조각: Val · Test 사진(학습에 쓰지 않음)을 9칸(1662×927, 이웃 칸과 70px 겹침)으로 나눠, 이물 라벨이 40px 안에 하나도 없고 채소가 30% 이상 보이는 칸만 쓴다.
배율: 원본을 2240 으로 줄일 때와 같게 조각은 768 로 넣는다. 다르면 물체 크기가 달라져 다른 시험이 된다.
한계: 이물이 있던 사진의 일부라 촬영 조건이 같다. 이물이 전혀 없는 라인에서 새로 찍은 사진을 대신하지 못한다.
"""
import base64
import csv
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
argv, sys.argv = sys.argv, sys.argv[:1]
s = importlib.util.spec_from_file_location("m131", ROOT / "scripts/131_rescore_all_models.py")
M = importlib.util.module_from_spec(s)
s.loader.exec_module(M)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

OUT, N, GAP, W, H, IMGSZ = ROOT / "data/normal_crops", 3, 40, 1662, 927, 768      # 768 / 1662 = 2240 / 4848
NAMES = {0: "잎/종이", 1: "플라스틱", 2: "나뭇가지", 3: "벌레", 5: "갈변", 6: "파/고추"}


def origin(i):
    return round(i % N * (4848 - W) / (N - 1)), round(i // N * (2704 - H) / (N - 1))


def crops():
    T = M.truths()
    for sp in ("val", "test"):
        for p in M.B.photos(sp):
            b, y = T[sp, "원래"][p.stem]
            g, im = b[y != 5], None
            for i in range(N * N):
                x0, y0 = origin(i)
                if any(a[0] < x0 + W + GAP and a[2] > x0 - GAP and a[1] < y0 + H + GAP and a[3] > y0 - GAP for a in g):
                    continue
                im = cv2.imread(str(p)) if im is None else im
                c = im[y0:y0 + H, x0:x0 + W]
                if (cv2.cvtColor(c[::8, ::8], cv2.COLOR_BGR2HSV)[..., 1] > 50).mean() >= .3:
                    yield sp, p.stem, i, c


def save(f, rows):
    with open(f, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)


def run():
    import yaml
    from src import registry
    from src.ensemble import EnsembleDetector
    w = lambda ms: [registry.find_weight(m) for m in ms]  # noqa: E731
    v = yaml.safe_load((ROOT / "configs/best_model_v11_2.yaml").read_text(encoding="utf-8"))
    D = {"exp050": EnsembleDetector(w(["exp050_v5_s_imgsz2240_aug_seed2"]), IMGSZ, ["none"]),
         "exp268": EnsembleDetector([ROOT / "models/final/service_single.pt"], IMGSZ, ["none"]),
         "ens_soup3": EnsembleDetector(w(M.B.SOUP), IMGSZ, ["none"], .7),
         "ens_v11_2": EnsembleDetector(w(v["models"]), IMGSZ, ["none"], .7, box_shift=v["box_shift"],
                                       helper={"class_id": 0, "weights": w(v["helper"]["models"]), "wbf_iou": .8})}     # 갈변 전담은 뺀다 (이물만 잰다)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, marks = [], []
    for sp, stem, i, c in crops():
        rows.append({"split": sp, "stem": stem, "cell": i})
        for n, d in D.items():
            for b, s_, k in zip(*map(np.asarray, d.predict_raw(c))):
                if s_ >= .25:
                    marks.append({"split": sp, "stem": stem, "cell": i, "model": n, "class": NAMES[int(k)], "conf": round(float(s_), 3), **{q: round(float(z), 1) for q, z in zip(("x1", "y1", "x2", "y2"), b)}})
    save(OUT / "crops.csv", rows), save(OUT / "marks.csv", marks)
    print(len(rows), "조각", len(marks), "표시")


def read(f):
    return list(csv.DictReader(open(f, encoding="utf-8-sig")))


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>정상 김치 확인</title>
<style>body{font:18px sans-serif;margin:12px;text-align:center;background:#fafafa;color:#222}h2,p{margin:8px}img{width:min(96vw,1100px);border:1px solid #bbb}
button{font-size:20px;padding:10px 22px;margin:6px 4px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer}button.on{background:#2563eb;color:#fff}</style>
<h2 id="n"></h2><p>이물이 보이나요? 나뭇잎 · 종이, 플라스틱 · 비닐, 나뭇가지, 벌레, 파 · 고추가 이물입니다. 갈변은 이물이 아닙니다.</p>
<div id="c"><button data-v="없음">1 없음 (정상)</button><button data-v="있음">2 있음</button><button data-v="모르겠음">3 모르겠음</button></div>
<img id="a"><div><button id="p">← 이전</button><button id="q">다음 →</button><button id="s">결과 저장</button></div>
<script>
const D=/*DATA*/[],K="kimchi_normal_crops",$=i=>document.getElementById(i);let A=JSON.parse(localStorage.getItem(K)||"{}"),i=0;
while(i<D.length-1&&A[i+1])i++;
function show(){$("n").textContent=`${i+1} / ${D.length} (답한 곳 ${Object.keys(A).length})`;$("a").src=D[i];
document.querySelectorAll("#c button").forEach(b=>b.classList.toggle("on",A[i+1]===b.dataset.v))}
function go(d){i=Math.max(0,Math.min(D.length-1,i+d));show()}
function set(v){A[i+1]=v;localStorage.setItem(K,JSON.stringify(A));i<D.length-1?go(1):show()}
document.querySelectorAll("#c button").forEach(b=>b.onclick=()=>set(b.dataset.v));$("p").onclick=()=>go(-1);$("q").onclick=()=>go(1);
onkeydown=e=>{const v={1:"없음",2:"있음",3:"모르겠음"}[e.key];if(v)set(v);if(e.key==="ArrowLeft")go(-1);if(e.key==="ArrowRight")go(1)};
$("s").onclick=()=>{const t="\\ufeffno,answer\\n"+D.map((_,k)=>`${k+1},${A[k+1]||""}`).join("\\n");const l=document.createElement("a");l.href=URL.createObjectURL(new Blob([t]));l.download="normal_crops.csv";l.click()};
show()</script></html>""".replace("\\\\", "\\")


def page(n=150):
    """무작위 150조각에 모델이 이물이라고 한 조각을 모두 더해 섞는다. 모델 표시는 화면에 보이지 않는다"""
    C = [(r["split"], r["stem"], r["cell"]) for r in read(OUT / "crops.csv")]
    hit = {(m["split"], m["stem"], m["cell"]) for m in read(OUT / "marks.csv") if m["class"] != "갈변"}
    rng = random.Random(132)
    pick = rng.sample(C, n)
    K = [(k, 1) for k in pick] + [(k, 0) for k in C if k in hit and k not in pick]
    rng.shuffle(K)
    save(OUT / "key.csv", [{"no": i + 1, "split": k[0], "stem": k[1], "cell": k[2], "random": q} for i, (k, q) in enumerate(K)])
    D = []
    for (sp, stem, i), _ in K:
        x, y = origin(int(i))
        im = cv2.resize(cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{stem}.jpg"))[y:y + H, x:x + W], (1200, 669), interpolation=cv2.INTER_AREA)
        D.append("data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode())
    (OUT / "index.html").write_text(PAGE.replace("/*DATA*/[]", json.dumps(D)), encoding="utf-8")
    print(OUT / "index.html", len(D), "조각")


def score(answers=None):
    C, marks, no = read(OUT / "crops.csv"), defaultdict(list), set()
    for m in read(OUT / "marks.csv"):
        marks[m["split"], m["stem"], m["cell"], m["model"]].append(m)
    if answers:     # 사람이 "이물 있음 · 모르겠음"이라고 한 조각은 정상이 아니므로 뺀다
        a = {r["no"]: r["answer"] for r in read(answers)}
        q = [a.get(k["no"]) for k in read(OUT / "key.csv") if k["random"] == "1" and a.get(k["no"])]
        print("무작위 조각 중 정상", q.count("없음"), "/", len(q))
        no = {(k["split"], k["stem"], k["cell"]) for k in read(OUT / "key.csv") if a.get(k["no"]) not in (None, "", "없음")}
    out = []
    for sp in ("val", "test", "합계"):
        K = [(r["split"], r["stem"], r["cell"]) for r in C if sp in (r["split"], "합계") and (r["split"], r["stem"], r["cell"]) not in no]
        for n in ("exp050", "exp268", "ens_soup3", "ens_v11_2"):
            r = {"사진": sp, "모델": n, "정상 조각": len(K)}
            for t in (.25, .5):
                bad = sum(any(float(m["conf"]) >= t and m["class"] != "갈변" for m in marks[(*k, n)]) for k in K)
                p, z = bad / len(K), 1.96
                d, e = 1 + z * z / len(K), z * np.sqrt(p * (1 - p) / len(K) + z * z / 4 / len(K) ** 2)
                r |= {f"이물로 잘못 표시 {t}": bad, f"비율 {t}": f"{p:.1%} ({(p + z * z / 2 / len(K) - e) / d:.1%} ~ {(p + z * z / 2 / len(K) + e) / d:.1%})"}
            for t in (.25, .5):     # ens_v11_2 는 갈변 전담을 뺐고 exp268 은 서비스에서 갈변을 표시하지 않는다
                r[f"갈변 표시 {t}"] = "" if n in ("ens_v11_2", "exp268") else sum(any(float(m["conf"]) >= t and m["class"] == "갈변" for m in marks[(*k, n)]) for k in K)
            out.append(r)
            print(*r.values())
    save(ROOT / "reports/normal_crops.csv", out)


if __name__ == "__main__":
    {"run": run, "score": lambda: score(*argv[2:]), "page": page}[argv[1]]()
