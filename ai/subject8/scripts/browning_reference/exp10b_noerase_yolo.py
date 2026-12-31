"""Exp 10-B: 작은 점을 지우는 증강을 끄고 exp374 를 학습한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp10b_noerase_yolo.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import shutil
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

m106 = load("m106", "106_train_relabel_v11.py")
t = m106.t

DATA_YAML = ROOT / "data/yolo_v10_aug/relabel12/data.yaml"
START_W = ROOT / "models/history/kimchi_v11/exp361_v11_relabel_from333_seed42.pt"
EXP_NAME = "exp374_v11_noerase_from361_seed42"
T = 1408

best_pt = ROOT / "models/history/kimchi_v11" / f"{EXP_NAME}.pt"
if not best_pt.exists():
    print(f"Training {EXP_NAME} (erasing=0.0, scale=0.25, hsv_h=0.025, hsv_s=0.6) on {DATA_YAML}...", flush=True)
    y = YOLO(str(START_W))
    y.train(
        data=str(DATA_YAML),
        epochs=6, imgsz=T, batch=4, device=0, seed=42, workers=0,
        lr0=0.00015, lrf=0.05, warmup_epochs=1, cos_lr=True,
        erasing=0.0, scale=0.25,
        hsv_h=0.025, hsv_s=0.6, hsv_v=0.6, flipud=0.5, fliplr=0.5,
        mosaic=0.3, close_mosaic=2,
        project=str(ROOT / "runs"), name=EXP_NAME, exist_ok=True, verbose=False,
    )
    shutil.copy2(ROOT / "runs" / EXP_NAME / "weights/best.pt", best_pt)  # 학습 결과를 Git 에 올리는 자리로 옮긴다
print("Trained:", best_pt, flush=True)

def infer_tiled(weight_path, split):
    model = YOLO(str(weight_path))
    stems = sorted(p.stem for p in (ROOT / f"data/yolo_v10/images/{split}").glob("*.jpg"))
    xs, ys = [0, 1146, 2292, 3440], [0, 1296]
    preds = []
    for st in stems:
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{split}/{st}.jpg"))
        tiles = [im[y:y+T, x:x+T] for y in ys for x in xs]
        res = model.predict(tiles, imgsz=T, conf=0.005, iou=0.6, classes=[5], verbose=False, device=0)
        all_b, all_c = [], []
        idx = 0
        for y in ys:
            for x in xs:
                r = res[idx]; idx += 1
                if len(r.boxes):
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    xyxy[:, [0, 2]] += x; xyxy[:, [1, 3]] += y
                    all_b.append(xyxy); all_c.append(r.boxes.conf.cpu().numpy())
        if all_b:
            bx = np.concatenate(all_b, 0); cf = np.concatenate(all_c, 0)
            keep = nms(torch.from_numpy(bx).float(), torch.from_numpy(cf).float(), 0.6).numpy()
            bx, cf = bx[keep], cf[keep]
            o = np.argsort(-cf)
            preds.append((bx[o], cf[o]))
        else:
            preds.append((np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
    return stems, preds

print("Running tiled 1408 inference for exp374...", flush=True)
val_st, p374_v = infer_tiled(best_pt, "val")
test_st, p374_t = infer_tiled(best_pt, "test")

_, PV = t.predict("val")
_, PT = t.predict("test")
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]

G_ai, A_ai = {}, {}
for r in t.rows("manifests/kimchi_v11/browning_labels.csv"):
    if r["label"] in ("갈변", "10px 미만"): G_ai.setdefault(r["stem"], []).append(t.xy(r))
    elif r["label"] == "애매": A_ai.setdefault(r["stem"], []).append(t.xy(r))
G_5h = {}
for r in t.rows("manifests/kimchi_v11_draft/browning_labels.csv"):
    if r["kind"] == "갈변": G_5h.setdefault(r["stem"], []).append(t.xy(r))
G_orig = {}
W, H = 4848, 2704
for sp in ("val", "test"):
    for p in sorted((ROOT / f"data/yolo_v10/labels/{sp}").glob("*.txt")):
        for line in p.read_text().splitlines():
            parts = line.split()
            if parts and int(parts[0]) == 5:
                cx, cy, bw, bh = map(float, parts[1:5])
                G_orig.setdefault(p.stem, []).append([(cx-bw/2)*W, (cy-bh/2)*H, (cx+bw/2)*W, (cy+bh/2)*H])

far = lambda x, b: t.iou(x, t.arr(b)).max(1) if len(b) and len(x) else np.zeros(len(x))
def score_one(st, preds, G_map, ignore_map=None):
    g = [t.arr(G_map.get(k, [])) for k in st]
    Q = []
    for (x, c), gg, k in zip(preds, g, st):
        if ignore_map is not None and len(x) and len(ignore_map.get(k, [])):
            d = (far(x, ignore_map[k]) > 0.1) & (far(x, gg) < 0.5)
            Q.append((x[~d], c[~d]))
        else:
            Q.append((x, c))
    m95, m50 = t.b.ap(t.b.hits(Q, g), Q, g)
    return float(m95), float(m50)

print("\n=== EXP 10-B: exp361 vs exp374 (erasing=0, scale=0.25, color-robust) ===")
for name, pv, pt in [
    ("exp361 (단독, 기본증강)", PV["exp361_v11_relabel_from333_seed42"], PT["exp361_v11_relabel_from333_seed42"]),
    ("exp374 (단독, erasing=0, scale=0.25)", p374_v, p374_t),
    ("relabel1 (6개)", t.b.fuse([PV[m] for m in RELABEL1], 0.7), t.b.fuse([PT[m] for m in RELABEL1], 0.7)),
    ("relabel1 + exp374 (7개)", t.b.fuse([PV[m] for m in RELABEL1] + [p374_v], 0.7), t.b.fuse([PT[m] for m in RELABEL1] + [p374_t], 0.7)),
]:
    v95, v50 = score_one(val_st, pv, G_ai, A_ai)
    t95, t50 = score_one(test_st, pt, G_ai, A_ai)
    h95, h50 = score_one(test_st, pt, G_5h, None)
    o95, o50 = score_one(test_st, pt, G_orig, None)
    print(f"  {name:38s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}")
