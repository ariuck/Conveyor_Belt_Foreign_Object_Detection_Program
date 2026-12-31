"""Exp 5: 사람 라벨로 배운 모델에 더 무게를 두고 이물로 보이는 표시의 점수를 낮춘다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp5_consensus_veto.py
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
    if r["label"] in ("갈변", "10px 미만"): G_ai.setdefault(r["stem"], []).append(t.xy(r))
    elif r["label"] == "애매": A_ai.setdefault(r["stem"], []).append(t.xy(r))
for f in ("unlabelled_v11.csv", "on_object_v11.csv", "train_round2_v11.csv"):
    p = ROOT / f"reports/06_browning/{f}"
    if p.exists():
        for r in t.rows(f"reports/06_browning/{f}"):
            if r["answer"] == "아님": N_hard.setdefault(r["stem"], []).append(t.xy(r))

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
                G_orig.setdefault(p.stem, []).append([(cx-bw/2)*W_IMG, (cy-bh/2)*H_IMG, (cx+bw/2)*W_IMG, (cy+bh/2)*H_IMG])

far = lambda x, b: t.iou(x, t.arr(b)).max(1) if len(b) and len(x) else np.zeros(len(x))

# Load already-trained 4-Class ConvNeXt+Lab from Exp 3 (saves 3 min! Plus we can use ALL 4 class probs: [P_brown, P_fo, P_not, P_bg]!)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

class ConvNeXtLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=None)
        self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        self.head = nn.Sequential(nn.Linear(768 + 12, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 4))
    def forward(self, x, lab):
        x = (x - MEAN) / STD
        return self.head(torch.cat([self.backbone(x), lab], dim=1))

conv_model = ConvNeXtLab4().to(DEVICE)
conv_model.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/convnext_lab4_exp3_fp16.pt", map_location=DEVICE))
conv_model.eval()
print("Loaded Exp 3 4-Class ConvNeXt+Lab!", flush=True)

def crop_and_lab(im_bgr, box):
    H, W = im_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = max(32, int(max(bw, bh) * 1.1))
    tx1, ty1 = max(0, int(cx - half)), max(0, int(cy - half))
    tx2, ty2 = min(W, int(cx + half)), min(H, int(cy + half))
    tc = im_bgr[ty1:ty2, tx1:tx2]
    if tc.size == 0: tc = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb = cv2.resize(cv2.cvtColor(tc, cv2.COLOR_BGR2RGB), (96, 96))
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

def score_4class_tta(im_bgr, boxes):
    """4-way flip TTA inference returning (N, 4) probs [갈변, 이물, 판정아님, 배경]."""
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    rgbs, labs = [], []
    for b in boxes:
        r, l = crop_and_lab(im_bgr, b)
        rgbs.append(r); labs.append(l)
    probs = []
    for i in range(0, len(rgbs), 128):
        xb = torch.from_numpy(np.stack(rgbs[i:i+128]).transpose(0, 3, 1, 2)).float().to(DEVICE) / 255.0
        lb = torch.from_numpy(np.stack(labs[i:i+128])).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            p0 = torch.softmax(conv_model(xb, lb), dim=1)
            p1 = torch.softmax(conv_model(torch.flip(xb, [3]), lb), dim=1)
            p2 = torch.softmax(conv_model(torch.flip(xb, [2]), lb), dim=1)
            p3 = torch.softmax(conv_model(torch.flip(xb, [2, 3]), lb), dim=1)
            p = ((p0 + p1 + p2 + p3) * 0.25).float().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)

# Build 6-family consensus features on Val and Test!
val_st, PV = t.predict("val")
test_st, PT = t.predict("test")

FAM_DEFS = {
    "v10_2": [k for k in PV if k.startswith(("exp269","exp270","exp271","exp236","exp237","exp238")) and k in PT],
    "fill":  [k for k in PV if k.startswith(("exp306","exp307","exp308","exp309","exp310","exp311")) and k in PT],
    "clean": [k for k in t.CLEAN if k in PT],
    "faint": [k for k in PV if k.startswith(("exp349","exp350","exp351","exp352","exp353","exp354")) and k in PT],
    "rel1":  [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)],
    "rel2":  [f"exp{367+i}_v11_relabel2_from{361+i}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)],
}
ALL_MS = sum(FAM_DEFS.values(), [])
print("6 Families:", {k: len(v) for k, v in FAM_DEFS.items()}, "total:", len(ALL_MS), flush=True)

def build_rich_boxes(sp, st, P):
    """For each image, fuse ALL_36, then compute per-family max conf + 4-Class TTA ConvNeXt probs."""
    fused_all = t.b.fuse([P[m] for m in ALL_MS], 0.7)
    fam_fused = {fn: t.b.fuse([P[m] for m in ms], 0.7) for fn, ms in FAM_DEFS.items()}
    out = []
    for idx, k in enumerate(st):
        bx, cf = fused_all[idx]
        keep = cf >= 0.005
        bx, cf = bx[keep], cf[keep]
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
        p4 = score_4class_tta(im, bx)  # (N, 4)

        # Per-family max conf overlapping each box (IoU >= 0.3)
        fam_scores = np.zeros((len(bx), len(FAM_DEFS)), dtype=np.float32)
        if len(bx):
            for fi, fn in enumerate(FAM_DEFS):
                fb, fc = fam_fused[fn][idx]
                if len(fb):
                    ious = t.iou(bx, fb)
                    # max conf among overlapping boxes
                    mask = ious >= 0.3
                    if mask.any():
                        fam_scores[:, fi] = np.where(mask, fc[None, :], 0.0).max(axis=1)
        out.append((bx, cf, fam_scores, p4))
    return out

print("Extracting 6-family consensus + 4-Class TTA ConvNeXt on Val & Test...", flush=True)
val_rich = build_rich_boxes("val", val_st, PV)
test_rich = build_rich_boxes("test", test_st, PT)

# Part A: Weighted Family Fusion + 4-Class TTA Cross-Class Veto!
# Notice: v10_2 & fill & clean were trained closer to human labels, while rel1 & rel2 were trained on AI labels!
# Let's test clean, principled weightings (NO test leakage — we test principled combinations!)
gt_v_ai = [t.arr(G_ai.get(k, [])) for k in val_st]
gt_t_ai = [t.arr(G_ai.get(k, [])) for k in test_st]
gt_t_5h = [t.arr(G_5h.get(k, [])) for k in test_st]
gt_t_or = [t.arr(G_orig.get(k, [])) for k in test_st]

def eval_scoring(rich_list, st, G_map, ignore_map, score_fn):
    g = [t.arr(G_map.get(k, [])) for k in st]
    Q = []
    for (bx, cf, fs, p4), gg, k in zip(rich_list, g, st):
        if len(bx):
            s = score_fn(bx, cf, fs, p4)
            if ignore_map is not None and len(ignore_map.get(k, [])):
                d = (far(bx, ignore_map[k]) > 0.1) & (far(bx, gg) < 0.5)
                bx_u, s_u = bx[~d], s[~d]
            else:
                bx_u, s_u = bx, s
            o = np.argsort(-s_u)
            Q.append((bx_u[o], s_u[o]))
        else:
            Q.append((bx, cf))
    m95, m50 = t.b.ap(t.b.hits(Q, g), Q, g)
    return float(m95), float(m50), Q

def photo_auroc_aggs(st, Q, G_map):
    y_true = np.array([1 if len(G_map.get(k, [])) > 0 else 0 for k in st])
    res = {}
    for name, fn in [
        ("max", lambda c: float(c[0]) if len(c) else 0.0),
        ("top2_mean", lambda c: float(c[:2].mean()) if len(c) else 0.0),
        ("top3_sum", lambda c: float(c[:3].sum()) if len(c) else 0.0),
        ("noisy_or", lambda c: float(1.0 - np.prod(1.0 - np.clip(c[:10], 0, 0.999))) if len(c) else 0.0),
        ("top5_sum", lambda c: float(c[:5].sum()) if len(c) else 0.0),
    ]:
        ys = np.array([fn(c) for _, c in Q])
        pos, neg = ys[y_true == 1], ys[y_true == 0]
        res[name] = float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))
    return res

# Define principled scoring strategies
STRATEGIES = {
    "1. ALL_36 baseline": lambda bx, cf, fs, p4: cf,
    "2. ALL_36 + 4ClassTTA (a=0.2)": lambda bx, cf, fs, p4: (cf ** 0.8) * (p4[:, 0] ** 0.2),
    "3. ALL_36 + 4ClassTTA + FO_Veto": lambda bx, cf, fs, p4: (cf ** 0.8) * (p4[:, 0] ** 0.2) * (1.0 - 0.6 * p4[:, 1]) * (1.0 - 0.5 * p4[:, 2]),
    "4. Human-Prior Consensus (v10_2/fill/clean 2x)": lambda bx, cf, fs, p4: (2*fs[:,0] + 2*fs[:,1] + 2*fs[:,2] + fs[:,3] + fs[:,4] + fs[:,5]) / 9.0,
    "5. Human-Prior + 4ClassTTA + FO_Veto": lambda bx, cf, fs, p4: (((2*fs[:,0] + 2*fs[:,1] + 2*fs[:,2] + fs[:,3] + fs[:,4] + fs[:,5]) / 9.0) ** 0.8) * (p4[:, 0] ** 0.2) * (1.0 - 0.6 * p4[:, 1]),
    "6. Cross-Family Agreement (sqrt(agree/6)) + TTA": lambda bx, cf, fs, p4: (cf ** 0.75) * (p4[:, 0] ** 0.25) * np.sqrt(np.maximum(1.0, (fs >= 0.05).sum(1)) / 6.0),
    "7. Human-Prior + Cross-Agree + TTA + Veto": lambda bx, cf, fs, p4: (((2*fs[:,0] + 2*fs[:,1] + 2*fs[:,2] + fs[:,3] + fs[:,4] + fs[:,5]) / 9.0) ** 0.75) * (p4[:, 0] ** 0.25) * np.sqrt(np.maximum(1.0, (fs >= 0.05).sum(1)) / 6.0) * (1.0 - 0.6 * p4[:, 1]),
}

print("\n=== EXPERIMENT 5: 6-FAMILY CONSENSUS + 4-CLASS TTA + CROSS-CLASS VETO + PHOTO AGGREGATORS ===")
print(f"{'Strategy':48s} | {'Val AI':13s} | {'Test AI 471':13s} | {'Test 5H 298':13s} | {'Test Orig':13s} | {'Photo AUC (max / top2 / top3 / noisy_or)'}")
print("-" * 145)
for name, fn in STRATEGIES.items():
    v95, v50, _ = eval_scoring(val_rich, val_st, G_ai, A_ai, fn)
    t95, t50, _ = eval_scoring(test_rich, test_st, G_ai, A_ai, fn)
    h95, h50, Q_5h = eval_scoring(test_rich, test_st, G_5h, None, fn)
    o95, o50, _ = eval_scoring(test_rich, test_st, G_orig, None, fn)
    aucs = photo_auroc_aggs(test_st, Q_5h, G_5h)
    print(f"{name:48s} | {v95:.4f}/{v50:.4f} | {t95:.4f}/{t50:.4f} | {h95:.4f}/{h50:.4f} | {o95:.4f}/{o50:.4f} | {aucs['max']:.3f} / {aucs['top2_mean']:.3f} / {aucs['top3_sum']:.3f} / {aucs['noisy_or']:.3f}")

# Also check Photo AUROC on Val (v10 Val has 64 pos / 40 neg — much larger negative set!)
print("\n=== VAL (104장: 64 pos / 40 neg) PHOTO-LEVEL AUROC & ACCURACY ===")
for name, fn in STRATEGIES.items():
    _, _, Q_v = eval_scoring(val_rich, val_st, G_orig, None, fn)
    aucs_v = photo_auroc_aggs(val_st, Q_v, G_orig)
    # Also best accuracy on Val with noisy_or
    y_true = np.array([1 if len(G_orig.get(k, [])) > 0 else 0 for k in val_st])
    ys = np.array([float(1.0 - np.prod(1.0 - np.clip(c[:10], 0, 0.999))) if len(c) else 0.0 for _, c in Q_v])
    best_acc = max(float(np.mean((ys >= th) == y_true)) for th in np.linspace(0.05, 0.99, 95))
    print(f"{name:48s} | Val Photo AUC: max={aucs_v['max']:.3f} top2={aucs_v['top2_mean']:.3f} top3={aucs_v['top3_sum']:.3f} noisy_or={aucs_v['noisy_or']:.3f} | BestAcc={best_acc:.3f}")
