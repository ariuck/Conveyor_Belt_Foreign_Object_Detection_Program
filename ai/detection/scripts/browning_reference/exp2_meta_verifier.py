"""Exp 2: DINOv2 특징과 배추 대비 Lab 색으로 갈변 표시의 순위를 다시 매긴다 (채택 안 함). 처음 실행할 때 DINOv2 가중치를 인터넷에서 받는다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp2_meta_verifier.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import pickle
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn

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

# Load ground truths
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

G_5h = {}
for r in t.rows("manifests/kimchi_v11_draft/browning_labels.csv"):
    if r["kind"] == "갈변":
        G_5h.setdefault(r["stem"], []).append(t.xy(r))

G_orig = {}
W_IMG, H_IMG = 4848, 2704
for sp in ("val", "test"):
    for p in sorted((ROOT / f"data/yolo_v10/labels/{sp}").glob("*.txt")):
        for line in p.read_text().splitlines():
            parts = line.split()
            if parts and int(parts[0]) == 5:
                cx, cy, bw, bh = map(float, parts[1:5])
                G_orig.setdefault(p.stem, []).append([(cx-bw/2)*W_IMG, (cy-bh/2)*H_IMG, (cx+bw/2)*W_IMG, (cy+bh/2)*H_IMG])

far = lambda x, b: t.iou(x, t.arr(b)).max(1) if len(b) and len(x) else np.zeros(len(x))

# Load local DINOv2 ViT-S/14
dinov2 = torch.hub.load(
    str(Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"),
    "dinov2_vits14", source="local", verbose=False
).to(DEVICE).eval()

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def extract_features_for_image(im_bgr, boxes, confs):
    """Extract DINOv2 (tight+context) + Cabbage-Relative Lab + Edge + Geometry features."""
    if len(boxes) == 0:
        return np.zeros((0, 768 + 20), dtype=np.float32)
    H, W = im_bgr.shape[:2]
    # Whole-image cabbage median Lab (downsampled for speed)
    small = cv2.resize(im_bgr, (W // 8, H // 8))
    small_lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Exclude very dark background (L < 40) when computing cabbage median
    mask = small_lab[:, :, 0] > 40
    med_lab = np.median(small_lab[mask], axis=0) if mask.any() else np.median(small_lab.reshape(-1, 3), axis=0)

    tight_crops, ctx_crops, phys_feats = [], [], []
    for (x1, y1, x2, y2), cf in zip(boxes, confs):
        bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        # 1) Tight crop (1:1 around box, min half=24)
        half_t = max(24, int(max(bw, bh) * 0.9))
        tx1, ty1 = max(0, int(cx - half_t)), max(0, int(cy - half_t))
        tx2, ty2 = min(W, int(cx + half_t)), min(H, int(cy + half_t))
        tc = im_bgr[ty1:ty2, tx1:tx2]
        if tc.size == 0:
            tc = np.zeros((48, 48, 3), dtype=np.uint8)

        # 2) Context crop (wider view, min half=96)
        half_c = max(96, int(max(bw, bh) * 2.5))
        cx1, cy1 = max(0, int(cx - half_c)), max(0, int(cy - half_c))
        cx2, cy2 = min(W, int(cx + half_c)), min(H, int(cy + half_c))
        cc = im_bgr[cy1:cy2, cx1:cx2]
        if cc.size == 0:
            cc = np.zeros((96, 96, 3), dtype=np.uint8)

        tight_crops.append(cv2.resize(cv2.cvtColor(tc, cv2.COLOR_BGR2RGB), (112, 112)))
        ctx_crops.append(cv2.resize(cv2.cvtColor(cc, cv2.COLOR_BGR2RGB), (112, 112)))

        # 3) Cabbage-Relative Lab + Local Ring Contrast + Edge Sharpness
        bx1, by1 = max(0, int(x1)), max(0, int(y1))
        bx2, by2 = min(W, max(bx1 + 2, int(x2))), min(H, max(by1 + 2, int(y2)))
        in_bgr = im_bgr[by1:by2, bx1:bx2]
        in_lab = cv2.cvtColor(in_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        in_mean = in_lab.mean(axis=(0, 1))
        in_std = in_lab.std(axis=(0, 1))

        # Local ring around box (2.5x)
        r_lab = cv2.cvtColor(cc, cv2.COLOR_BGR2LAB).astype(np.float32)
        ring_mean = np.median(r_lab.reshape(-1, 3), axis=0)

        # Relative to local ring & whole cabbage
        d_ring = in_mean - ring_mean
        d_img = in_mean - med_lab
        de_ring = float(np.linalg.norm(d_ring))

        # Edge sharpness (Sobel gradient magnitude on tight crop vs interior)
        gray = cv2.cvtColor(tc, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        edge_mean, edge_p90 = float(gmag.mean()), float(np.percentile(gmag, 90))

        # Darkest 10% L inside box (captures tiny dark spot inside loose box)
        l_p10 = float(np.percentile(in_lab[:, :, 0], 10)) - float(ring_mean[0])
        a_p90 = float(np.percentile(in_lab[:, :, 1], 90)) - float(ring_mean[1])
        b_p90 = float(np.percentile(in_lab[:, :, 2], 90)) - float(ring_mean[2])

        phys_feats.append([
            in_mean[0]/255.0, in_mean[1]/255.0, in_mean[2]/255.0,
            in_std[0]/50.0, in_std[1]/50.0, in_std[2]/50.0,
            d_ring[0]/50.0, d_ring[1]/30.0, d_ring[2]/30.0, de_ring/50.0,
            d_img[0]/50.0, d_img[1]/30.0, d_img[2]/30.0,
            l_p10/50.0, a_p90/30.0, b_p90/30.0,
            edge_mean, edge_p90,
            np.log1p(bw) / 6.0, np.log1p(bh) / 6.0,
        ])

    # Batch DINOv2 inference
    def run_dino(crops):
        out = []
        for i in range(0, len(crops), 128):
            batch = np.stack(crops[i:i+128]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            x = (torch.from_numpy(batch).to(DEVICE) - MEAN) / STD
            with torch.no_grad(), torch.amp.autocast("cuda"):
                emb = dinov2(x).float().cpu().numpy()
            out.append(emb)
        return np.concatenate(out, axis=0)

    e_tight = run_dino(tight_crops)
    e_ctx = run_dino(ctx_crops)
    phys = np.array(phys_feats, dtype=np.float32)
    return np.concatenate([e_tight, e_ctx, phys], axis=1)

# Build Train dataset from relabel6_train.pkl
print("Loading relabel6_train.pkl...", flush=True)
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
tr_st, P_tr = pickle.load(open(t.b.CACHE / "relabel6_train.pkl", "rb"))
tr_models = [m for m in RELABEL1 if m in P_tr]
if not tr_models:
    tr_models = list(P_tr.keys())
print(f"Train stems: {len(tr_st)}, models: {len(tr_models)}", flush=True)

X_list, y_list, w_list = [], [], []
fused_tr = t.b.fuse([P_tr[m] for m in tr_models], 0.7)
for k, (bx, cf) in zip(tr_st, fused_tr):
    keep = cf >= 0.04
    bx, cf = bx[keep], cf[keep]
    g, a, no = far(bx, G_ai.get(k, [])), far(bx, A_ai.get(k, [])), far(bx, N_hard.get(k, []))
    # Ignore AI 애매 (do not punish as negative!)
    use = (g >= 0.5) | ((g < 0.2) & (a <= 0.1))
    bx_u, cf_u = bx[use], cf[use]
    g_u, no_u = g[use], no[use]

    # Also add GT positives and hard negatives
    gt_boxes = t.arr(G_ai.get(k, []))
    hn_boxes = t.arr(N_hard.get(k, []))
    all_b = np.concatenate([bx_u, gt_boxes, hn_boxes]) if (len(bx_u) + len(gt_boxes) + len(hn_boxes)) else np.zeros((0, 4))
    if len(all_b) == 0:
        continue
    all_c = np.concatenate([cf_u, np.full(len(gt_boxes), 0.5), np.full(len(hn_boxes), 0.2)])
    ys = [1.0 if gi >= 0.5 else 0.0 for gi in g_u] + [1.0] * len(gt_boxes) + [0.0] * len(hn_boxes)
    ws = [1.0 if gi >= 0.5 else (3.0 if ni > 0.3 else 0.5) for gi, ni in zip(g_u, no_u)] + [1.0] * len(gt_boxes) + [3.0] * len(hn_boxes)

    im = cv2.imread(str(ROOT / f"data/yolo_v10/images/train/{k}.jpg"))
    feat = extract_features_for_image(im, all_b, all_c)
    X_list.append(feat)
    y_list.extend(ys)
    w_list.extend(ws)

X_tr = np.concatenate(X_list, axis=0)
y_tr = np.array(y_list, dtype=np.float32)
w_tr = np.array(w_list, dtype=np.float32)
print(f"Train samples: {len(y_tr)} (pos={int(y_tr.sum())}, hard_neg={int((w_tr==3).sum())}, feat_dim={X_tr.shape[1]})", flush=True)

# Standardize features
mu = X_tr.mean(axis=0, keepdims=True)
sd = X_tr.std(axis=0, keepdims=True) + 1e-6
X_tr_n = (X_tr - mu) / sd

class MetaNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

# Train 5-seed ensemble MLP on GPU
X_t = torch.from_numpy(X_tr_n).to(DEVICE)
y_t = torch.from_numpy(y_tr).to(DEVICE)
w_t = torch.from_numpy(w_tr).to(DEVICE)

nets = []
for seed in range(5):
    torch.manual_seed(seed)
    model = MetaNet(X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    N = len(X_t)
    for ep in range(25):
        model.train()
        perm = torch.randperm(N, device=DEVICE)
        for i in range(0, N, 512):
            idx = perm[i:i+512]
            loss = (bce(model(X_t[idx]), y_t[idx]) * w_t[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    nets.append(model)
print("Trained 5-seed MetaNet!", flush=True)

def score_feats(feat):
    if len(feat) == 0:
        return np.zeros(0, dtype=np.float32)
    xn = torch.from_numpy((feat - mu) / sd).to(DEVICE)
    with torch.no_grad():
        preds = [torch.sigmoid(m(xn)).cpu().numpy() for m in nets]
    return np.mean(preds, axis=0)

# Evaluate on Val and Test for both relabel1 (6) and ALL_36!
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
    print(f"\n=== EXP 2 META-VERIFIER ON {arm_name} ===", flush=True)
    cache_sp = {}
    for sp, st, P in [("val", val_st, PV), ("test", test_st, PT)]:
        fused = t.b.fuse([P[m] for m in ms], 0.7)
        D_raw, D_filt, V_raw, V_filt = [], [], [], []
        g_ai = [t.arr(G_ai.get(k, [])) for k in st]
        for k, (bx, cf), gg in zip(st, fused, g_ai):
            keep = cf >= 0.005
            bx, cf = bx[keep], cf[keep]
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
            feat = extract_features_for_image(im, bx, cf)
            vs = score_feats(feat)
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

    # Select alpha strictly on Val AI (split-half check)
    grid = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
    Dv_r, Vv_r, Dv_f, Vv_f, gv_ai = cache_sp["val"]
    val_res = {}
    for a in grid:
        Q = rerank(Dv_f, Vv_f, a)
        val_res[a] = t.b.ap(t.b.hits(Q, gv_ai), Q, gv_ai)
    print("Val AI:", {a: (round(float(v[0]), 4), round(float(v[1]), 4)) for a, v in val_res.items()})

    # Split-half check on Val
    n_val = len(gv_ai)
    ok = True
    for i, h_idx in enumerate((np.arange(n_val // 2), np.arange(n_val // 2, n_val))):
        o_idx = np.arange(n_val // 2, n_val) if i == 0 else np.arange(n_val // 2)
        best_h = max(grid, key=lambda a: t.b.ap(t.b.hits(rerank(Dv_f, Vv_f, a), gv_ai), rerank(Dv_f, Vv_f, a), gv_ai, h_idx)[0])
        p0 = t.b.ap(t.b.hits(rerank(Dv_f, Vv_f, 0.0), gv_ai), rerank(Dv_f, Vv_f, 0.0), gv_ai, o_idx)[0]
        pk = t.b.ap(t.b.hits(rerank(Dv_f, Vv_f, best_h), gv_ai), rerank(Dv_f, Vv_f, best_h), gv_ai, o_idx)[0]
        ok &= bool(pk > p0)
        print(f"  Val half {i}: best_a={best_h} -> other half {p0:.4f} -> {pk:.4f}")
    best_a = max(grid, key=lambda a: val_res[a][0])
    print(f"  Split-half passed={ok}, best_a={best_a}")

    # Score Test at a=0 and a=best_a across ALL GT sets + Photo AUROC!
    Dt_r, Vt_r, Dt_f, Vt_f, gt_ai = cache_sp["test"]
    gt_5h = [t.arr(G_5h.get(k, [])) for k in test_st]
    gt_orig = [t.arr(G_orig.get(k, [])) for k in test_st]
    for a in sorted(set([0.0, best_a, 0.3])):
        Qf = rerank(Dt_f, Vt_f, a)
        Qr = rerank(Dt_r, Vt_r, a)
        ai95, ai50 = t.b.ap(t.b.hits(Qf, gt_ai), Qf, gt_ai)
        h95, h50 = t.b.ap(t.b.hits(Qr, gt_5h), Qr, gt_5h)
        o95, o50 = t.b.ap(t.b.hits(Qr, gt_orig), Qr, gt_orig)
        auc5 = photo_auroc(test_st, Qr, G_5h)
        print(f"  Test a={a:.1f} | AI={ai95:.4f}/{ai50:.4f} | 5H={h95:.4f}/{h50:.4f} | Orig={o95:.4f}/{o50:.4f} | PhotoAUC(5H)={auc5:.4f}")
