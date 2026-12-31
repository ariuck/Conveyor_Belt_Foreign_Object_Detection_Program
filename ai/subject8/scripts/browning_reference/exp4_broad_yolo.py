"""Exp 4: AI 가 애매하다고 본 Train 1,744곳까지 갈변으로 넣고 exp373 을 학습한다 (채택 안 함).

쓰는 법: .venv/bin/python scripts/browning_reference/exp4_broad_yolo.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import os
import random
import shutil
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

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
r57 = t.load("b57", "57_label_rule_test_v10.py")
t31 = r57.t31

OUT = ROOT / "data/yolo_v10_aug/broad_v11"
W, H, T = 4848, 2704, 1408
EXP_NAME = "exp373_v11_broad_from333_seed42"

# 1. Build Broad-Label tiled dataset (AI 갈변 + 10px 미만 + AI 애매 ALL as class 5!)
if not (OUT / "done.txt").is_file():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "images").mkdir(parents=True)
    (OUT / "labels").mkdir()
    pos, neg, rng = {}, {}, random.Random(373)
    for q in t.rows("manifests/kimchi_v11/browning_labels.csv"):
        if q["split"] == "train" and q["label"] in ("갈변", "10px 미만", "애매"):
            pos.setdefault(q["stem"], []).append(t.xy(q))
    for f in ("unlabelled_v11.csv", "on_object_v11.csv", "train_round2_v11.csv"):
        p = ROOT / f"reports/06_browning/{f}"
        if p.exists():
            for q in t.rows(f"reports/06_browning/{f}"):
                if q["split"] == "train" and q["answer"] == "아님":
                    neg.setdefault(q["stem"], []).append(t.xy(q))

    n_tiles, n_pos = 0, 0
    for f in sorted((ROOT / "data/yolo_v10/images/train").glob("*.jpg")):
        gt = [b for b in t31.load_gt(ROOT / f"data/yolo_v10/labels/train/{f.stem}.txt") if b[0] != 5]
        yes = [(5, a / W, b / H, c / W, d / H) for a, b, c, d in pos.get(f.stem, [])]
        x0, y0 = rng.randint(0, W - T), rng.randint(0, H - T)
        wins = [(x0, y0, x0 + T, y0 + T)]
        inside = lambda b, w: w[0] <= b[1] * W and b[3] * W <= w[2] and w[1] <= b[2] * H and b[4] * H <= w[3]
        for b in yes:
            while sum(inside(b, w) for w in wins) < 1 and max((b[3] - b[1]) * W, (b[4] - b[2]) * H) < 900:
                wins.append(r57.near(rng, b))
        hard = [(0, a / W, b / H, c / W, d / H) for a, b, c, d in neg.get(f.stem, [])]
        hard += [b for b in gt if b[0] in (0, 2, 3) and max((b[3] - b[1]) * W, (b[4] - b[2]) * H) < 300]
        for b in hard:
            if not any(inside(b, w) for w in wins):
                wins.append(r57.near(rng, b))
        im = cv2.imread(str(f))
        for k, w in enumerate(wins):
            cv2.imwrite(str(OUT / "images" / f"{f.stem}_t{k}.jpg"), im[w[1]:w[3], w[0]:w[2]], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (OUT / "labels" / f"{f.stem}_t{k}.txt").write_text("\n".join(t31.tile_labels(gt + yes, w, W, H)) + "\n", encoding="utf-8")
        n_tiles += len(wins)
        n_pos += len(yes)
    names = yaml.safe_load((ROOT / "data/yolo_v10_aug/clean_keep/data.yaml").read_text(encoding="utf-8"))["names"]
    (OUT / "data.yaml").write_text(yaml.safe_dump({"path": str(OUT), "train": "images", "val": str(ROOT / "data/yolo_v11/images/val"), "names": names}, sort_keys=False), encoding="utf-8")
    (OUT / "done.txt").write_text(f"tiles={n_tiles} pos={n_pos}\n", encoding="utf-8")
    print(f"Built broad_v11: tiles={n_tiles}, train_browning(incl 애매)={n_pos}", flush=True)
else:
    print("Using existing broad_v11:", (OUT / "done.txt").read_text().strip(), flush=True)

# 2. Train exp373 (8 epochs from exp333, seed42, same lr0=0.0003 as exp361)
from ultralytics import YOLO
best_pt = ROOT / "models/history/kimchi_v11" / f"{EXP_NAME}.pt"
if not best_pt.exists():
    start_w = str(t31.registry.find_weight(t.CLEAN[0]))
    print(f"Training {EXP_NAME} from {start_w}...", flush=True)
    y = YOLO(start_w)
    y.train(
        data=str(OUT / "data.yaml"),
        epochs=8, imgsz=T, batch=4, device=0, seed=42, workers=0,
        lr0=0.0003, lrf=0.05, warmup_epochs=1, cos_lr=True,
        hsv_h=0.015, hsv_s=0.4, hsv_v=0.6, flipud=0.5, fliplr=0.5,
        mosaic=0.5, close_mosaic=2,
        project=str(ROOT / "runs"), name=EXP_NAME, exist_ok=True, verbose=False,
    )
    shutil.copy2(ROOT / "runs" / EXP_NAME / "weights/best.pt", best_pt)  # 학습 결과를 Git 에 올리는 자리로 옮긴다
print("Trained:", best_pt, flush=True)

# 3. Tiled 1408 inference on Val & Test for exp373 and head-to-head comparison vs exp361 (same seed42)!
import torch

def infer_tiled(weight_path, split):
    model = YOLO(str(weight_path))
    stems = sorted(p.stem for p in (ROOT / f"data/yolo_v10/images/{split}").glob("*.jpg"))
    # Standard 1408 overlapping grid covering 4848x2704
    xs = [0, 1146, 2292, 3440]
    ys = [0, 1296]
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
                    xyxy[:, [0, 2]] += x
                    xyxy[:, [1, 3]] += y
                    all_b.append(xyxy)
                    all_c.append(r.boxes.conf.cpu().numpy())
        if all_b:
            bx = np.concatenate(all_b, axis=0)
            cf = np.concatenate(all_c, axis=0)
            # NMS across tiles
            from torchvision.ops import nms
            keep = nms(torch.from_numpy(bx).float(), torch.from_numpy(cf).float(), 0.6).numpy()
            bx, cf = bx[keep], cf[keep]
            o = np.argsort(-cf)
            preds.append((bx[o], cf[o]))
        else:
            preds.append((np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
    return stems, preds

print("Running tiled 1408 inference for exp373 on Val & Test...", flush=True)
val_st, p373_val = infer_tiled(best_pt, "val")
test_st, p373_test = infer_tiled(best_pt, "test")

# Compare against cached exp361 (exact same start weight exp333, seed42) and ALL_36!
_, PV = t.predict("val")
_, PT = t.predict("test")
p361_val = PV["exp361_v11_relabel_from333_seed42"]
p361_test = PT["exp361_v11_relabel_from333_seed42"]

G_ai, A_ai = {}, {}
for r in t.rows("manifests/kimchi_v11/browning_labels.csv"):
    if r["label"] in ("갈변", "10px 미만"): G_ai.setdefault(r["stem"], []).append(t.xy(r))
    elif r["label"] == "애매": A_ai.setdefault(r["stem"], []).append(t.xy(r))
G_5h = {}
for r in t.rows("manifests/kimchi_v11_draft/browning_labels.csv"):
    if r["kind"] == "갈변": G_5h.setdefault(r["stem"], []).append(t.xy(r))
G_orig = {}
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

def photo_auroc(st, Q, G_map):
    y_true = np.array([1 if len(G_map.get(k, [])) > 0 else 0 for k in st])
    y_score = np.array([float(c.max()) if len(c) else 0.0 for _, c in Q])
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))

print("\n=== EXP 4 HEAD-TO-HEAD: exp361 (AI 엄격 라벨) vs exp373 (AI 갈변+애매 넓힌 라벨, same seed42) ===")
for name, pv, pt in [
    ("exp361 (단독, AI엄격)", p361_val, p361_test),
    ("exp373 (단독, AI+애매)", p373_val, p373_test),
    ("exp361 + exp373 (2개 융합)", t.b.fuse([p361_val, p373_val], 0.7), t.b.fuse([p361_test, p373_test], 0.7)),
]:
    v95, v50 = score_one(val_st, pv, G_ai, A_ai)
    t95, t50 = score_one(test_st, pt, G_ai, A_ai)
    h95, h50 = score_one(test_st, pt, G_5h, None)
    o95, o50 = score_one(test_st, pt, G_orig, None)
    auc5 = photo_auroc(test_st, pt, G_5h)
    print(f"{name:28s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f} | PhotoAUC={auc5:.4f}")
