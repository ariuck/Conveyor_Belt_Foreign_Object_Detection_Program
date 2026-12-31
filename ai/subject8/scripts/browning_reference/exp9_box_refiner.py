"""Exp 9: 작은 갈변의 박스 위치를 다듬는 모델을 학습한다 (채택 안 함).

쓰는 법: .venv/bin/python scripts/browning_reference/exp9_box_refiner.py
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

G_ai, A_ai = {}, {}
for r in t.rows("manifests/kimchi_v11/browning_labels.csv"):
    if r["label"] in ("갈변", "10px 미만"): G_ai.setdefault(r["stem"], []).append(t.xy(r))
    elif r["label"] == "애매": A_ai.setdefault(r["stem"], []).append(t.xy(r))
far = lambda x, b: t.iou(x, t.arr(b)).max(1) if len(b) and len(x) else np.zeros(len(x))

val_st, PV = t.predict("val")
test_st, PT = t.predict("test")
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]

fused_v = t.b.fuse([PV[m] for m in RELABEL1], 0.7)
fused_t = t.b.fuse([PT[m] for m in RELABEL1], 0.7)

def eval_boxes(st, fused, transform_fn=None):
    g = [t.arr(G_ai.get(k, [])) for k in st]
    Q = []
    for (bx, cf), gg, k in zip(fused, g, st):
        keep = cf >= 0.005
        bx, cf = bx[keep].copy(), cf[keep]
        if len(bx) and transform_fn is not None:
            bx = transform_fn(bx, k)
        aa = A_ai.get(k, [])
        if len(bx) and len(aa):
            d = (far(bx, aa) > 0.1) & (far(bx, gg) < 0.5)
            bx, cf = bx[~d], cf[~d]
        o = np.argsort(-cf) if len(cf) else np.array([], int)
        Q.append((bx[o], cf[o]) if len(o) else (bx, cf))
    m95, m50 = t.b.ap(t.b.hits(Q, g), Q, g)
    return float(m95), float(m50)

# Part A: Systematic box scale calibration strictly on Val AI
print("=== EXP 9 PART A: BOX SCALE CALIBRATION (Val AI) ===", flush=True)
def scale_boxes(bx, s):
    cx = 0.5 * (bx[:, 0] + bx[:, 2]); cy = 0.5 * (bx[:, 1] + bx[:, 3])
    hw = 0.5 * (bx[:, 2] - bx[:, 0]) * s; hh = 0.5 * (bx[:, 3] - bx[:, 1]) * s
    return np.stack([cx - hw, cy - hh, cx + hw, cy + hh], axis=1)

best_s, best_v = 1.0, 0.0
for s in (0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10):
    v95, v50 = eval_boxes(val_st, fused_v, lambda b, k, s=s: scale_boxes(b, s))
    t95, t50 = eval_boxes(test_st, fused_t, lambda b, k, s=s: scale_boxes(b, s))
    print(f"  scale={s:.2f} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f}", flush=True)
    if v95 > best_v: best_v, best_s = v95, s

# Part B: Trained Sub-Pixel Box Offset Regressor on 1:1 tight crops (64x64)
print("\n=== EXP 9 PART B: TRAINED SUB-PIXEL BOX OFFSET REGRESSOR ===", flush=True)
tr_st, P_tr = pickle.load(open(t.b.CACHE / "relabel6_train.pkl", "rb"))
tr_models = [m for m in RELABEL1 if m in P_tr] or list(P_tr.keys())
fused_tr = t.b.fuse([P_tr[m] for m in tr_models], 0.7)

def crop_box_1to1(im_bgr, box):
    """Exact 2.0x context crop centered on box, resized to 64x64 so box spans [0.25..0.75] of crop."""
    H, W = im_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    # Use fixed 2.0x of (bw, bh) so offsets are normalized by (bw, bh)
    px1, py1 = int(round(cx - bw)), int(round(cy - bh))
    px2, py2 = int(round(cx + bw)), int(round(cy + bh))
    pad_l, pad_t = max(0, -px1), max(0, -py1)
    pad_r, pad_b = max(0, px2 - W), max(0, py2 - H)
    crop = im_bgr[max(0, py1):min(H, py2), max(0, px1):min(W, px2)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    if crop.size == 0:
        crop = np.zeros((64, 64, 3), dtype=np.uint8)
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (64, 64))

crops_tr, tgts_tr = [], []
rng = random.Random(42)
for k, (bx, cf) in zip(tr_st, fused_tr):
    gt = t.arr(G_ai.get(k, []))
    if len(gt) == 0: continue
    im = cv2.imread(str(ROOT / f"data/yolo_v10/images/train/{k}.jpg"))
    # 1) Matched predicted boxes (IoU >= 0.5)
    keep = cf >= 0.05
    bx_k = bx[keep]
    if len(bx_k):
        ious = t.iou(bx_k, gt)
        mi = ious.argmax(1)
        mv = ious[np.arange(len(bx_k)), mi]
        for b, gidx, iv in zip(bx_k, mi, mv):
            if iv >= 0.5 and max(b[2]-b[0], b[3]-b[1]) < 150:
                g = gt[gidx]
                bw, bh = max(4.0, b[2]-b[0]), max(4.0, b[3]-b[1])
                delta = np.clip([(g[0]-b[0])/bw, (g[1]-b[1])/bh, (g[2]-b[2])/bw, (g[3]-b[3])/bh], -0.35, 0.35)
                crops_tr.append(crop_box_1to1(im, b))
                tgts_tr.append(delta.astype(np.float32))
    # 2) Jittered GT boxes (teaches exact sub-pixel centering!)
    for g in gt:
        bw, bh = max(4.0, g[2]-g[0]), max(4.0, g[3]-g[1])
        if max(bw, bh) >= 150: continue
        for _ in range(2):
            j = np.array([rng.uniform(-0.18, 0.18)*bw, rng.uniform(-0.18, 0.18)*bh,
                          rng.uniform(-0.18, 0.18)*bw, rng.uniform(-0.18, 0.18)*bh])
            b = g + j
            if b[2] - b[0] < 3 or b[3] - b[1] < 3: continue
            bw2, bh2 = b[2]-b[0], b[3]-b[1]
            delta = np.clip([(g[0]-b[0])/bw2, (g[1]-b[1])/bh2, (g[2]-b[2])/bw2, (g[3]-b[3])/bh2], -0.35, 0.35)
            crops_tr.append(crop_box_1to1(im, b))
            tgts_tr.append(delta.astype(np.float32))

crops_tr = np.stack(crops_tr)
tgts_tr = np.stack(tgts_tr)
print(f"Box refiner train samples: {len(tgts_tr)}, mean |delta|={np.abs(tgts_tr).mean():.4f}", flush=True)

class RefDS(Dataset):
    def __init__(self, x, y): self.x, self.y = x, y
    def __len__(self): return len(self.x)
    def __getitem__(self, i):
        im, d = self.x[i].copy(), self.y[i].copy()
        if random.random() < 0.5:  # horizontal flip
            im = im[:, ::-1].copy()
            d = np.array([-d[2], d[1], -d[0], d[3]], dtype=np.float32)
        if random.random() < 0.5:  # vertical flip
            im = im[::-1, :].copy()
            d = np.array([d[0], -d[3], d[2], -d[1]], dtype=np.float32)
        return torch.from_numpy(im.transpose(2,0,1)).float()/255.0, torch.from_numpy(d)

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1,3,1,1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1,3,1,1)

class BoxRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=M.ConvNeXt_Tiny_Weights.DEFAULT)
        self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU(), nn.Linear(128, 4))
    def forward(self, x):
        return 0.35 * torch.tanh(self.backbone((x - MEAN) / STD))

torch.manual_seed(42)
ref = BoxRefiner().to(DEVICE)
opt = torch.optim.AdamW(ref.parameters(), lr=2e-4, weight_decay=1e-2)
dl = DataLoader(RefDS(crops_tr, tgts_tr), batch_size=128, shuffle=True, num_workers=0, pin_memory=True)
EPOCHS = 8
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(dl))
crit = nn.SmoothL1Loss(beta=0.05)
scaler = torch.amp.GradScaler("cuda")

for ep in range(EPOCHS):
    ref.train(); tot_l, n = 0.0, 0
    for xb, yb in dl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            loss = crit(ref(xb), yb)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tot_l += loss.item() * len(yb); n += len(yb)
    if ep in (0, 3, EPOCHS-1):
        print(f"  Refiner ep {ep+1}/{EPOCHS} SmoothL1={tot_l/n:.5f}", flush=True)
ref.eval()

# Precompute refined offsets on Val & Test
ref_deltas = {}
for sp, st, fused in [("val", val_st, fused_v), ("test", test_st, fused_t)]:
    ref_deltas[sp] = {}
    for k, (bx, cf) in zip(st, fused):
        keep = cf >= 0.005
        bx_k = bx[keep]
        if len(bx_k) == 0:
            ref_deltas[sp][k] = np.zeros((0, 4), np.float32)
            continue
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
        cs = [crop_box_1to1(im, b) for b in bx_k]
        outs = []
        for i in range(0, len(cs), 128):
            xb = torch.from_numpy(np.stack(cs[i:i+128]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
            with torch.no_grad(), torch.amp.autocast("cuda"):
                d0 = ref(xb)
                d1 = ref(torch.flip(xb, [3]))
                d1 = torch.stack([-d1[:,2], d1[:,1], -d1[:,0], d1[:,3]], dim=1)
                outs.append((0.5 * (d0 + d1)).float().cpu().numpy())
        ref_deltas[sp][k] = np.concatenate(outs, axis=0)

print("\n=== EXP 9 PART B RESULTS (blend alpha on relabel1) ===", flush=True)
for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
    def apply_ref(bx, k, sp, alpha=alpha):
        d = ref_deltas[sp][k]
        bw = np.maximum(4.0, bx[:, 2] - bx[:, 0])
        bh = np.maximum(4.0, bx[:, 3] - bx[:, 1])
        small = (np.maximum(bw, bh) < 150).astype(np.float32)[:, None]
        shift = np.stack([d[:,0]*bw, d[:,1]*bh, d[:,2]*bw, d[:,3]*bh], axis=1) * alpha * small
        return bx + shift
    v95, v50 = eval_boxes(val_st, fused_v, lambda b, k, a=alpha: apply_ref(b, k, "val", a))
    t95, t50 = eval_boxes(test_st, fused_t, lambda b, k, a=alpha: apply_ref(b, k, "test", a))
    print(f"  alpha={alpha:.2f} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f}", flush=True)
