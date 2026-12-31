"""Exp 3: 표시마다 잘라 갈변 · 이물 · 아님 · 배추로 나누는 ConvNeXt 확인 모델을 학습하고 채점한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp3_convnext4.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import pickle
import random
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as M

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

m106 = load("m106", "106_train_relabel_v11.py")
t = m106.t
DEVICE = "cuda"
W_IMG, H_IMG = 4848, 2704

# Ground truths
G_ai, A_ai, N_hard = {}, {}, {}
for r in t.rows("manifests/kimchi_v11/browning_labels.csv"):
    if r["label"] in ("갈변", "10px 미만"):
        G_ai.setdefault(r["stem"], []).append(t.xy(r))
    elif r["label"] == "애매":
        A_ai.setdefault(r["stem"], []).append(t.xy(r))
for f in ("unlabelled_v11.csv", "on_object_v11.csv", "train_round2_v11.csv"):
    p = ROOT / f"reports/06_browning/{f}"
    if p.exists():
        for r in t.rows(f"reports/06_browning/{f}"):
            if r["answer"] == "아님":
                N_hard.setdefault(r["stem"], []).append(t.xy(r))

# Foreign object boxes (class 0..4: leaf, plastic, twig, bug, scallion) in Train
FO_tr = {}
for p in sorted((ROOT / "data/yolo_v10/labels/train").glob("*.txt")):
    for line in p.read_text().splitlines():
        parts = line.split()
        if parts and int(parts[0]) in (0, 1, 2, 3, 4):
            cx, cy, bw, bh = map(float, parts[1:5])
            FO_tr.setdefault(p.stem, []).append([(cx-bw/2)*W_IMG, (cy-bh/2)*H_IMG, (cx+bw/2)*W_IMG, (cy+bh/2)*H_IMG])

G_5h = {}
for r in t.rows("manifests/kimchi_v11_draft/browning_labels.csv"):
    if r["kind"] == "갈변":
        G_5h.setdefault(r["stem"], []).append(t.xy(r))

G_orig = {}
for sp in ("val", "test"):
    for p in sorted((ROOT / f"data/yolo_v10/labels/{sp}").glob("*.txt")):
        for line in p.read_text().splitlines():
            parts = line.split()
            if parts and int(parts[0]) == 5:
                cx, cy, bw, bh = map(float, parts[1:5])
                G_orig.setdefault(p.stem, []).append([(cx-bw/2)*W_IMG, (cy-bh/2)*H_IMG, (cx+bw/2)*W_IMG, (cy+bh/2)*H_IMG])

far = lambda x, b: t.iou(x, t.arr(b)).max(1) if len(b) and len(x) else np.zeros(len(x))

def crop_dual_and_lab(im_bgr, box):
    """Return 96x96 RGB tight crop (1:1 around box) + 12 Lab relative stats."""
    H, W = im_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    # Tight 1:1 crop (min 64x64)
    half = max(32, int(max(bw, bh) * 1.1))
    tx1, ty1 = max(0, int(cx - half)), max(0, int(cy - half))
    tx2, ty2 = min(W, int(cx + half)), min(H, int(cy + half))
    tc = im_bgr[ty1:ty2, tx1:tx2]
    if tc.size == 0:
        tc = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb = cv2.resize(cv2.cvtColor(tc, cv2.COLOR_BGR2RGB), (96, 96))

    # Ring Lab stats
    bx1, by1 = max(0, int(x1)), max(0, int(y1))
    bx2, by2 = min(W, max(bx1 + 2, int(x2))), min(H, max(by1 + 2, int(y2)))
    in_lab = cv2.cvtColor(im_bgr[by1:by2, bx1:bx2], cv2.COLOR_BGR2LAB).astype(np.float32)
    tc_lab = cv2.cvtColor(tc, cv2.COLOR_BGR2LAB).astype(np.float32)
    in_m = in_lab.mean(axis=(0, 1))
    rg_m = np.median(tc_lab.reshape(-1, 3), axis=0)
    d = in_m - rg_m
    l_p10 = float(np.percentile(in_lab[:, :, 0], 10)) - float(rg_m[0])
    a_p90 = float(np.percentile(in_lab[:, :, 1], 90)) - float(rg_m[1])
    b_p90 = float(np.percentile(in_lab[:, :, 2], 90)) - float(rg_m[2])
    lab_f = np.array([
        in_m[0]/255.0, in_m[1]/255.0, in_m[2]/255.0,
        d[0]/50.0, d[1]/30.0, d[2]/30.0, float(np.linalg.norm(d))/50.0,
        l_p10/50.0, a_p90/30.0, b_p90/30.0,
        np.log1p(bw)/6.0, np.log1p(bh)/6.0,
    ], dtype=np.float32)
    return rgb, lab_f

# Build 4-class training crops in memory (~12K 96x96 uint8 = ~330MB RAM, super fast!)
print("Building 4-class training crops...", flush=True)
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
tr_st, P_tr = pickle.load(open(t.b.CACHE / "relabel6_train.pkl", "rb"))
tr_models = [m for m in RELABEL1 if m in P_tr] or list(P_tr.keys())
fused_tr = t.b.fuse([P_tr[m] for m in tr_models], 0.7)

rng = random.Random(42)
imgs_tr, labs_tr, cls_tr = [], [], []  # 0=갈변, 1=이물(잎/가지 등), 2=판정아님, 3=배추배경

for k, (bx, cf) in zip(tr_st, fused_tr):
    im = cv2.imread(str(ROOT / f"data/yolo_v10/images/train/{k}.jpg"))
    # Class 0: GT browning (AI 갈변)
    for b in G_ai.get(k, []):
        rgb, lf = crop_dual_and_lab(im, b)
        imgs_tr.append(rgb); labs_tr.append(lf); cls_tr.append(0)
    # Class 1: Foreign objects (especially leaves/twigs/bugs, sample up to 4 per img)
    fos = [b for b in FO_tr.get(k, []) if max(b[2]-b[0], b[3]-b[1]) < 400]
    for b in rng.sample(fos, min(4, len(fos))):
        rgb, lf = crop_dual_and_lab(im, b)
        imgs_tr.append(rgb); labs_tr.append(lf); cls_tr.append(1)
    # Class 2: Hard negatives (judged '아님')
    for b in N_hard.get(k, []):
        rgb, lf = crop_dual_and_lab(im, b)
        imgs_tr.append(rgb); labs_tr.append(lf); cls_tr.append(2)
    # Class 3: Low-conf unlabelled detector false alarms (not overlapping GT, AI 애매, or FO)
    keep = cf >= 0.05
    bx_k = bx[keep]
    if len(bx_k):
        g = far(bx_k, G_ai.get(k, []))
        a = far(bx_k, A_ai.get(k, []))
        fo_ov = far(bx_k, FO_tr.get(k, []))
        bg_idx = np.where((g < 0.1) & (a < 0.1) & (fo_ov < 0.1))[0]
        if len(bg_idx):
            for idx in rng.sample(list(bg_idx), min(4, len(bg_idx))):
                rgb, lf = crop_dual_and_lab(im, bx_k[idx])
                imgs_tr.append(rgb); labs_tr.append(lf); cls_tr.append(3)

imgs_tr = np.stack(imgs_tr)
labs_tr = np.stack(labs_tr)
cls_tr = np.array(cls_tr, dtype=np.int64)
counts = [int((cls_tr == c).sum()) for c in range(4)]
print(f"4-Class dataset built: total={len(cls_tr)}, counts(갈변/이물/판정아님/배경)={counts}", flush=True)

class PatchDS(Dataset):
    def __init__(self, imgs, labs, ys, aug=True):
        self.imgs, self.labs, self.ys, self.aug = imgs, labs, ys, aug
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        im = self.imgs[i].copy()
        if self.aug:
            if random.random() < 0.5: im = im[:, ::-1].copy()
            if random.random() < 0.5: im = im[::-1, :].copy()
            if random.random() < 0.5: im = np.rot90(im, random.randint(1, 3)).copy()
        x = torch.from_numpy(im.transpose(2, 0, 1)).float() / 255.0
        return x, torch.from_numpy(self.labs[i]), self.ys[i]

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

class ConvNeXtLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=M.ConvNeXt_Tiny_Weights.DEFAULT)
        self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        self.head = nn.Sequential(
            nn.Linear(768 + 12, 128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, 4)
        )
    def forward(self, x, lab):
        x = (x - MEAN) / STD
        f = self.backbone(x)
        return self.head(torch.cat([f, lab], dim=1))

torch.manual_seed(42)
model = ConvNeXtLab4().to(DEVICE)
# Class weights: emphasize hard negatives (class 2) and balance
cw = torch.tensor([1.0, 1.2, 2.5, 1.0], device=DEVICE)
crit = nn.CrossEntropyLoss(weight=cw)
opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
dl = DataLoader(PatchDS(imgs_tr, labs_tr, cls_tr, aug=True), batch_size=96, shuffle=True, num_workers=0, pin_memory=True)
EPOCHS = 8
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(dl))
scaler = torch.amp.GradScaler("cuda")

for ep in range(EPOCHS):
    model.train()
    tot_loss, correct, tot = 0.0, 0, 0
    for xb, lb, yb in dl:
        xb, lb, yb = xb.to(DEVICE, non_blocking=True), lb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            logits = model(xb, lb)
            loss = crit(logits, yb)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot_loss += loss.item() * len(yb)
        correct += int((logits.argmax(1) == yb).sum())
        tot += len(yb)
    print(f"Epoch {ep+1}/{EPOCHS} | loss={tot_loss/tot:.4f} | train_acc={correct/tot:.4f}", flush=True)

model.eval()
# Save model
save_p = ROOT / "models/history/kimchi_v11/convnext_lab4_exp3.pt"
save_p.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), save_p)

def score_boxes(im_bgr, boxes):
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float32)
    rgbs, labs = [], []
    for b in boxes:
        r, l = crop_dual_and_lab(im_bgr, b)
        rgbs.append(r); labs.append(l)
    probs = []
    for i in range(0, len(rgbs), 128):
        xb = torch.from_numpy(np.stack(rgbs[i:i+128]).transpose(0, 3, 1, 2)).float().to(DEVICE) / 255.0
        lb = torch.from_numpy(np.stack(labs[i:i+128])).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            p = torch.softmax(model(xb, lb), dim=1)[:, 0].float().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)

# Evaluate on Val & Test for relabel1 (6) and ALL_36
val_st, PV = t.predict("val")
test_st, PT = t.predict("test")
V10_2 = [k for k in PV if k.startswith(("exp269","exp270","exp271","exp236","exp237","exp238"))]
FILL = [k for k in PV if k.startswith(("exp306","exp307","exp308","exp309","exp310","exp311"))]
FAINT = [k for k in PV if k.startswith(("exp349","exp350","exp351","exp352","exp353","exp354"))]
RELABEL2 = [f"exp{367+i}_v11_relabel2_from{361+i}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]

ARMS = {
    "relabel1 (6)": [m for m in RELABEL1 if m in PT],
    "ALL_36": [m for m in V10_2 + FILL + list(t.CLEAN) + FAINT + RELABEL1 + RELABEL2 if m in PT],
}

def photo_auroc(st, Q, G_map):
    y_true = np.array([1 if len(G_map.get(k, [])) > 0 else 0 for k in st])
    y_score = np.array([float(c.max()) if len(c) else 0.0 for _, c in Q])
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))

for arm_name, ms in ARMS.items():
    print(f"\n=== EXP 3 FINE-TUNED 4-CLASS CONVNEXT+LAB ON {arm_name} ===", flush=True)
    cache_sp = {}
    for sp, st, P in [("val", val_st, PV), ("test", test_st, PT)]:
        fused = t.b.fuse([P[m] for m in ms], 0.7)
        D_raw, D_filt, V_raw, V_filt = [], [], [], []
        g_ai = [t.arr(G_ai.get(k, [])) for k in st]
        for k, (bx, cf), gg in zip(st, fused, g_ai):
            keep = cf >= 0.005
            bx, cf = bx[keep], cf[keep]
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
            vs = score_boxes(im, bx)
            D_raw.append((bx, cf)); V_raw.append(vs)
            aa = A_ai.get(k, [])
            if len(bx) and len(aa):
                d = (far(bx, aa) > 0.1) & (far(bx, gg) < 0.5)
                D_filt.append((bx[~d], cf[~d])); V_filt.append(vs[~d])
            else:
                D_filt.append((bx, cf)); V_filt.append(vs)
        cache_sp[sp] = (D_raw, V_raw, D_filt, V_filt, g_ai)

    def rerank(D, V, a):
        Q = []
        for (x, c), v in zip(D, V):
            if len(x):
                s = np.where((x[:, 2:] - x[:, :2]).max(1) >= 200, c, (c ** (1 - a)) * (v ** a))
                o = np.argsort(-s)
                Q.append((x[o], s[o]))
            else:
                Q.append((x, c))
        return Q

    grid = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    Dv_r, Vv_r, Dv_f, Vv_f, gv_ai = cache_sp["val"]
    val_res = {a: t.b.ap(t.b.hits(rerank(Dv_f, Vv_f, a), gv_ai), rerank(Dv_f, Vv_f, a), gv_ai) for a in grid}
    print("Val AI:", {a: (round(float(v[0]), 4), round(float(v[1]), 4)) for a, v in val_res.items()})

    best_a = max(grid, key=lambda a: val_res[a][0])
    Dt_r, Vt_r, Dt_f, Vt_f, gt_ai = cache_sp["test"]
    gt_5h = [t.arr(G_5h.get(k, [])) for k in test_st]
    gt_orig = [t.arr(G_orig.get(k, [])) for k in test_st]
    for a in sorted(set([0.0, best_a, 0.2, 0.3, 0.5])):
        Qf = rerank(Dt_f, Vt_f, a)
        Qr = rerank(Dt_r, Vt_r, a)
        ai95, ai50 = t.b.ap(t.b.hits(Qf, gt_ai), Qf, gt_ai)
        h95, h50 = t.b.ap(t.b.hits(Qr, gt_5h), Qr, gt_5h)
        o95, o50 = t.b.ap(t.b.hits(Qr, gt_orig), Qr, gt_orig)
        auc5 = photo_auroc(test_st, Qr, G_5h)
        print(f"  Test a={a:.1f} | AI={ai95:.4f}/{ai50:.4f} | 5H={h95:.4f}/{h50:.4f} | Orig={o95:.4f}/{o50:.4f} | PhotoAUC(5H)={auc5:.4f}")
