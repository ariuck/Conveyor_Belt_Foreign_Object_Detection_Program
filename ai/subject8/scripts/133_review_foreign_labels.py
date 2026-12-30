"""이물 라벨 가운데 의심되는 곳만 모아 사람이 확인하는 화면을 만든다.

    .venv/bin/python scripts/133_review_foreign_labels.py page              → data/review_foreign/index.html (회사 사진이라 Git 에 올리지 않는다)
    .venv/bin/python scripts/133_review_foreign_labels.py check 받은파일.csv   지금 라벨과 답이 다른 곳을 보여 준다 (라벨은 바꾸지 않는다)
목록: reports/label_review/foreign_items.csv. 기준 질문(R)은 같은 물체에 종류가 섞인 경우, 나머지는 한 곳씩 묻는다.
지금 라벨과 모델의 의견은 화면에 보이지 않는다. 보이면 그쪽으로 답이 끌린다.
"""
import base64
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ITEMS, OUT = ROOT / "reports/label_review/foreign_items.csv", ROOT / "data/review_foreign"
KINDS = ["잎/종이", "플라스틱", "나뭇가지", "벌레", "파/고추", "라벨 없음", "모르겠음"]
RULES = {"R1": "꽃이 마른 채 붙어 있는 가지. 하나로 정한다면?", "R2": "솔잎 한 가닥. 하나로 정한다면?", "R3": "잎 없이 떨어진 가는 줄기 토막. 하나로 정한다면?",
         "R4": "스티로폼에서 떨어진 작은 부스러기. 라벨을 단다면 플라스틱, 달지 않는다면 라벨 없음"}

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>이물 라벨 확인</title>
<style>body{font:18px sans-serif;margin:12px;text-align:center;background:#fafafa;color:#222}h2,p{margin:8px}img{max-width:96vw;border:1px solid #bbb}ul{display:inline-block;text-align:left;font-size:16px;margin:4px}
button{font-size:19px;padding:9px 16px;margin:5px 3px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer}button.on{background:#2563eb;color:#fff}</style>
<h2 id="n"></h2><p id="t"></p><div id="c"></div><img id="a"><div><button id="p">← 이전</button><button id="q">다음 →</button><button id="s">결과 저장</button></div>
<ul><li>잎/종이: 납작하고 얇은 잎 · 종이. 잎자루가 붙은 잎도 잎</li><li>플라스틱: 플라스틱 · 비닐 · 돌 · 금속 · 끈</li><li>나뭇가지: 나무 막대 · 가지 · 솔방울</li><li>벌레: 다리나 몸통이 보이는 것</li>
<li>라벨 없음: 배추(진한 초록 잎 포함) · 갈변 · 그림자 · 머리카락</li></ul>
<script>
const D=/*DATA*/[],B=/*KINDS*/[],K="kimchi_review_foreign",$=i=>document.getElementById(i);let A=JSON.parse(localStorage.getItem(K)||"{}"),i=0;
while(i<D.length-1&&A[D[i][0]])i++;
B.forEach((v,k)=>{const b=document.createElement("button");b.textContent=`${k+1} ${v}`;b.dataset.v=v;b.onclick=()=>set(v);$("c").append(b)});
function show(){$("n").textContent=`${i+1} / ${D.length} (답한 곳 ${Object.keys(A).length})`;$("t").textContent=D[i][1];$("a").src=D[i][2];
document.querySelectorAll("#c button").forEach(b=>b.classList.toggle("on",A[D[i][0]]===b.dataset.v))}
function go(d){i=Math.max(0,Math.min(D.length-1,i+d));show()}
function set(v){A[D[i][0]]=v;localStorage.setItem(K,JSON.stringify(A));i<D.length-1?go(1):show()}
$("p").onclick=()=>go(-1);$("q").onclick=()=>go(1);
onkeydown=e=>{const v=B[+e.key-1];if(v)set(v);if(e.key==="ArrowLeft")go(-1);if(e.key==="ArrowRight")go(1)};
$("s").onclick=()=>{const t="\\ufeffid,answer\\n"+D.map(d=>`${d[0]},${A[d[0]]||""}`).join("\\n");const l=document.createElement("a");l.href=URL.createObjectURL(new Blob([t]));l.download="foreign_labels.csv";l.click()};
show()</script></html>""".replace("\\\\", "\\")


def read(f):
    return list(csv.DictReader(open(f, encoding="utf-8-sig")))


def view(r, ctx, size):
    im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{r['split']}/{r['stem']}.jpg"))
    b = np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
    h, c = int(max(ctx * max(b[2] - b[0], b[3] - b[1]), 40 * ctx)), ((b[:2] + b[2:]) / 2).astype(int)
    z = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_CONSTANT)[c[1]:c[1] + 2 * h, c[0]:c[0] + 2 * h]
    k = size / (2 * h)
    z = cv2.resize(z, (size, size), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    a = ((b - np.tile(c, 2) + h) * k).astype(int)
    cv2.rectangle(z, (a[0] - 4, a[1] - 4), (a[2] + 4, a[3] + 4), (255, 80, 0), 2)
    return z


def page():
    G = defaultdict(list)
    for r in read(ITEMS):
        G[r["id"]].append(r)
    D = []
    for i, v in G.items():
        if i in RULES:      # 목록에서 고르게 최대 8곳
            z = [view(r, .7, 300) for r in v[::max(1, len(v) // 8)][:8]]
            z += [np.full_like(z[0], 250)] * (-len(z) % 4)
            im = np.vstack([np.hstack(z[k:k + 4]) for k in range(0, len(z), 4)])
        else:
            im = np.hstack([view(v[0], .75, 560), view(v[0], 2.5, 560)])
        D.append([i, RULES.get(i, "파란 네모 안은 무엇인가? (왼쪽 확대 · 오른쪽 주변)"), "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [1, 88])[1]).decode()])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(PAGE.replace("/*DATA*/[]", json.dumps(D, ensure_ascii=False)).replace("/*KINDS*/[]", json.dumps(KINDS, ensure_ascii=False)), encoding="utf-8")
    print(OUT / "index.html", len(D), "문항")


def check(f):
    a = {r["id"]: r["answer"] for r in read(f)}
    n = Counter()
    for r in read(ITEMS):
        v = a.get(r["id"]) or "답 없음"
        n[r["split"], "그대로" if v == r["label"] else v if v in ("모르겠음", "답 없음") else "바뀜"] += 1
        if v not in (r["label"], "모르겠음", "답 없음"):
            print(r["id"], r["split"], r["stem"], r["label"], "→", v)
    print(dict(n))


if __name__ == "__main__":
    {"page": page, "check": lambda: check(sys.argv[2])}[sys.argv[1]]()
