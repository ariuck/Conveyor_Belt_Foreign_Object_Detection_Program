"""Exp 10-A: Swin-T 확인 모델을 학습하고 채점한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp10a_swin_vit.py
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
from ultralytics import YOLO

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

G_ai, A_ai, N_hard = {}, {}, {}
for r in t.rows("manifests/kimchi_v11/browning_labels.csv"):
    if r["label"] in ("갈변", "10px 미만"): G_ai.setdefault(r["stem"], []).append(t.xy(r))
    elif r["label"] == "애매": A_ai.setdefault(r["stem"], []).append(t.xy(r))
for f in ("unlabelled_v11.csv", "on_object_v11.csv", "train_round2_v11.csv"):
    p = ROOT / f"reports/06_browning/{f}"
    if p.exists():
        for r in t.rows(f"reports/06_browning/{f}"):
            if r["answer"] == "아님": N_hard.setdefault(r["stem"], []).append(t.xy(r))

FO_tr = {}
for p in sorted((ROOT / "data/yolo_v10/labels/train").glob("*.txt")):
    for line in p.read_text().splitlines():
        parts = line.split()
        if parts and int(parts[0]) in (0, 1, 2, 3, 4):
            cx, cy, bw, bh = map(float, parts[1:5])
            FO_tr.setdefault(p.stem, []).append([(cx-bw/2)*W_IMG, (cy-bh/2)*H_IMG, (cx+bw/2)*W_IMG, (cy+bh/2)*H_IMG])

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

def crop_dual_lab(im_bgr, box, sz=96):
    H, W = im_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    ht = max(32, int(max(bw, bh) * 1.05))
    tc = im_bgr[max(0, int(cy-ht)):min(H, int(cy+ht)), max(0, int(cx-ht)):min(W, int(cx+ht))]
    if tc.size == 0: tc = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb_t = cv2.resize(cv2.cvtColor(tc, cv2.COLOR_BGR2RGB), (sz, sz))
    hc = max(96, int(max(bw, bh) * 2.8))
    cc = im_bgr[max(0, int(cy-hc)):min(H, int(cy+hc)), max(0, int(cx-hc)):min(W, int(cx+hc))]
    if cc.size == 0: cc = np.zeros((96, 96, 3), dtype=np.uint8)
    rgb_c = cv2.resize(cv2.cvtColor(cc, cv2.COLOR_BGR2RGB), (sz, sz))

    bx1, by1 = max(0, int(x1)), max(0, int(y1))
    bx2, by2 = min(W, max(bx1 + 2, int(x2))), min(H, max(by1 + 2, int(y2)))
    in_lab = cv2.cvtColor(im_bgr[by1:by2, bx1:bx2], cv2.COLOR_BGR2LAB).astype(np.float32)
    cc_lab = cv2.cvtColor(cc, cv2.COLOR_BGR2LAB).astype(np.float32)
    in_m = in_lab.mean(axis=(0, 1))
    rg_m = np.median(cc_lab.reshape(-1, 3), axis=0)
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
    return rgb_t, rgb_c, lab_f

print("Building Dual-Crop dataset for Swin-T + Hard-Negative Mining...", flush=True)
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
tr_st, P_tr = pickle.load(open(t.b.CACHE / "relabel6_train.pkl", "rb"))
tr_models = [m for m in RELABEL1 if m in P_tr] or list(P_tr.keys())
fused_tr = t.b.fuse([P_tr[m] for m in tr_models], 0.7)

rng = random.Random(777)
t_imgs, c_imgs, labs_tr, cls_tr = [], [], [], []
for k, (bx, cf) in zip(tr_st, fused_tr):
    im = cv2.imread(str(ROOT / f"data/yolo_v10/images/train/{k}.jpg"))
    for b in G_ai.get(k, []):
        rt, rc, lf = crop_dual_lab(im, b)
        t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(0)
    # Include both GT foreign objects AND high-conf detector boxes overlapping foreign objects!
    fos = [b for b in FO_tr.get(k, []) if max(b[2]-b[0], b[3]-b[1]) < 400]
    for b in rng.sample(fos, min(4, len(fos))):
        rt, rc, lf = crop_dual_lab(im, b)
        t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(1)
    for b in N_hard.get(k, []):
        rt, rc, lf = crop_dual_lab(im, b)
        t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(2)
    keep = cf >= 0.05
    bx_k, cf_k = bx[keep], cf[keep]
    if len(bx_k):
        g, a, fo_ov = far(bx_k, G_ai.get(k, [])), far(bx_k, A_ai.get(k, [])), far(bx_k, FO_tr.get(k, []))
        # Hard-negative mining: top-conf unlabelled boxes overlapping FO -> class 1!
        fo_hn = np.where((g < 0.1) & (a < 0.1) & (fo_ov >= 0.2))[0]
        for idx in fo_hn[:2]:
            rt, rc, lf = crop_dual_lab(im, bx_k[idx])
            t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(1)
        # Hard-negative background: highest conf non-GT non-ambiguous boxes -> class 3
        bg_idx = np.where((g < 0.1) & (a < 0.1) & (fo_ov < 0.1))[0]
        for idx in bg_idx[:4]:
            rt, rc, lf = crop_dual_lab(im, bx_k[idx])
            t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(3)

t_imgs, c_imgs = np.stack(t_imgs), np.stack(c_imgs)
labs_tr, cls_tr = np.stack(labs_tr), np.array(cls_tr, dtype=np.int64)
print(f"Swin-T dataset: {len(cls_tr)} samples, counts={[int((cls_tr==i).sum()) for i in range(4)]}", flush=True)

class DualDS(Dataset):
    def __init__(self, ti, ci, lb, ys): self.ti, self.ci, self.lb, self.ys = ti, ci, lb, ys
    def __len__(self): return len(self.ti)
    def __getitem__(self, i):
        a, b = self.ti[i].copy(), self.ci[i].copy()
        if random.random() < 0.5: a, b = a[:, ::-1].copy(), b[:, ::-1].copy()
        if random.random() < 0.5: a, b = a[::-1, :].copy(), b[::-1, :].copy()
        if random.random() < 0.5:
            k = random.randint(1, 3)
            a, b = np.rot90(a, k).copy(), np.rot90(b, k).copy()
        # Mild brightness/contrast jitter for session generalization (G09 <-> G12)
        if random.random() < 0.5:
            g = random.uniform(0.85, 1.15)
            a = np.clip(a.astype(np.float32) * g, 0, 255).astype(np.uint8)
            b = np.clip(b.astype(np.float32) * g, 0, 255).astype(np.uint8)
        return (torch.from_numpy(a.transpose(2,0,1)).float()/255.0,
                torch.from_numpy(b.transpose(2,0,1)).float()/255.0,
                torch.from_numpy(self.lb[i]), self.ys[i])

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1,3,1,1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1,3,1,1)

class DualSwinLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.swin_t(weights=M.Swin_T_Weights.DEFAULT)
        self.backbone.head = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(768 * 2 + 12, 256), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(256, 4)
        )
    def forward(self, xt, xc, lab):
        ft = self.backbone((xt - MEAN) / STD)
        fc = self.backbone((xc - MEAN) / STD)
        return self.head(torch.cat([ft, fc, lab], dim=1))

torch.manual_seed(777); random.seed(777)
swin = DualSwinLab4().to(DEVICE)
cw = torch.tensor([1.0, 1.2, 2.5, 1.0], device=DEVICE)
crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
opt = torch.optim.AdamW(swin.parameters(), lr=1.5e-4, weight_decay=2e-2)
dl = DataLoader(DualDS(t_imgs, c_imgs, labs_tr, cls_tr), batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
EPOCHS = 8
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(dl))
scaler = torch.amp.GradScaler("cuda")

for ep in range(EPOCHS):
    swin.train(); tot, ok = 0, 0
    for xt, xc, lb, yb in dl:
        xt, xc, lb, yb = xt.to(DEVICE), xc.to(DEVICE), lb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            lg = swin(xt, xc, lb); loss = crit(lg, yb)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        ok += int((lg.argmax(1) == yb).sum()); tot += len(yb)
    if ep in (0, 3, EPOCHS-1):
        print(f"[Swin-T] ep {ep+1}/{EPOCHS} acc={ok/tot:.4f}", flush=True)
swin.eval()
torch.save(swin.state_dict(), ROOT / "models/history/kimchi_v11/dual_swint_lab4_exp10.pt")

# Load ConvNeXt 3-Verifier too for true CNN + ViT (4-Verifier) Ensemble!
class ConvNeXtLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=None)
        self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        self.head = nn.Sequential(nn.Linear(768 + 12, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 4))
    def forward(self, x, lab):
        return self.head(torch.cat([self.backbone((x - MEAN) / STD), lab], dim=1))

class DualConvNeXtLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=None)
        self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        self.head = nn.Sequential(nn.Linear(768 * 2 + 12, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 4))
    def forward(self, xt, xc, lab):
        return self.head(torch.cat([self.backbone((xt - MEAN) / STD), self.backbone((xc - MEAN) / STD), lab], dim=1))

m_single = ConvNeXtLab4().to(DEVICE)
m_single.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/convnext_lab4_exp3_fp16.pt", map_location=DEVICE))
m_single.eval()
m_duals = []
for sd in (42, 123):
    dm = DualConvNeXtLab4().to(DEVICE)
    dm.load_state_dict(torch.load(ROOT / f"models/history/kimchi_v11/dual_convnext_lab4_s{sd}_fp16.pt", map_location=DEVICE))
    dm.eval(); m_duals.append(dm)

# Real FO Detector
fo_yolo = YOLO(str(ROOT / "models/history/kimchi_v6/soup3_v6_cp3_seed42.pt"))
val_st, PV = t.predict("val")
test_st, PT = t.predict("test")
FO_PREDS = {}
for sp, st in [("val", val_st), ("test", test_st)]:
    FO_PREDS[sp] = {}
    for k in st:
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
        r = fo_yolo.predict(im, imgsz=2240, conf=0.15, classes=[0, 1, 2, 3, 6], verbose=False, device=0)[0]
        FO_PREDS[sp][k] = (r.boxes.xyxy.cpu().numpy().astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32)) if len(r.boxes) else (np.zeros((0,4),np.float32), np.zeros(0,np.float32))
del fo_yolo; torch.cuda.empty_cache()

def ioa_max(bb, fb, fc):
    if len(bb) == 0 or len(fb) == 0: return np.zeros(len(bb), dtype=np.float32)
    b, f = bb[:, None, :], fb[None, :, :]
    inter = np.maximum(0.0, np.minimum(b[...,2], f[...,2]) - np.maximum(b[...,0], f[...,0])) * np.maximum(0.0, np.minimum(b[...,3], f[...,3]) - np.maximum(b[...,1], f[...,1]))
    return (inter / np.maximum(1.0, (b[...,2]-b[...,0])*(b[...,3]-b[...,1])) * fc[None, :]).max(1).astype(np.float32)

def score_cnn_vit(im_bgr, boxes):
    if len(boxes) == 0: return np.zeros((0,4),np.float32), np.zeros((0,4),np.float32)
    ts, cs, ls = [], [], []
    for b in boxes:
        rt, rc, lf = crop_dual_lab(im_bgr, b)
        ts.append(rt); cs.append(rc); ls.append(lf)
    p_swin, p_ens = [], []
    for i in range(0, len(ts), 64):
        xt = torch.from_numpy(np.stack(ts[i:i+64]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
        xc = torch.from_numpy(np.stack(cs[i:i+64]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
        lb = torch.from_numpy(np.stack(ls[i:i+64])).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            pw = 0.5 * (torch.softmax(swin(xt, xc, lb), 1) + torch.softmax(swin(torch.flip(xt,[3]), torch.flip(xc,[3]), lb), 1))
            ps = 0.5 * (torch.softmax(m_single(xt, lb), 1) + torch.softmax(m_single(torch.flip(xt,[3]), lb), 1))
            pd = sum(0.5 * (torch.softmax(dm(xt, xc, lb), 1) + torch.softmax(dm(torch.flip(xt,[3]), torch.flip(xc,[3]), lb), 1)) for dm in m_duals)
            pe = (ps + pd + 1.5 * pw) / 4.5
        p_swin.append(pw.float().cpu().numpy())
        p_ens.append(pe.float().cpu().numpy())
    return np.concatenate(p_swin, 0), np.concatenate(p_ens, 0)

RELABEL2 = [f"exp{367+i}_v11_relabel2_from{361+i}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
V10_2 = [k for k in PV if k.startswith(("exp269","exp270","exp271","exp236","exp237","exp238")) and k in PT]
FILL  = [k for k in PV if k.startswith(("exp306","exp307","exp308","exp309","exp310","exp311")) and k in PT]
FAINT = [k for k in PV if k.startswith(("exp349","exp350","exp351","exp352","exp353","exp354")) and k in PT]

ARMS = {
    "relabel1 (6)": RELABEL1,
    "clean+rel1+rel2 (18)": list(t.CLEAN) + RELABEL1 + RELABEL2,
    "ALL_36": V10_2 + FILL + list(t.CLEAN) + FAINT + RELABEL1 + RELABEL2,
}

print("\n=== EXPERIMENT 10-A: SWIN-T (ViT) + CONVNEXT (CNN) 4-VERIFIER + FO-DETECTOR VETO ===", flush=True)
for arm_name, ms in ARMS.items():
    print(f"\n--- {arm_name} ---", flush=True)
    cache = {}
    for sp, st, P in [("val", val_st, PV), ("test", test_st, PT)]:
        fused = t.b.fuse([P[m] for m in ms], 0.7)
        items = []
        for k, (bx, cf) in zip(st, fused):
            keep = cf >= 0.005
            bx, cf = bx[keep], cf[keep]
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
            pw, pe = score_cnn_vit(im, bx)
            fo_ioa = ioa_max(bx, *FO_PREDS[sp][k])
            items.append((bx, cf, pw, pe, fo_ioa))
        cache[sp] = items

    for label, use_ens, w_fo, w_not, w_det in [
        ("Swin-T ViT only + FO-Det", False, 0.9, 0.8, 0.7),
        ("CNN+ViT 4-Verifier + FO-Det", True, 0.9, 0.8, 0.7),
        ("CNN+ViT 4-Verifier (strong veto)", True, 0.95, 0.9, 0.8),
    ]:
        def run_e(sp, st, G_map, ignore_map):
            g = [t.arr(G_map.get(k, [])) for k in st]
            Q = []
            for (bx, cf, pw, pe, fo_ioa), gg, k in zip(cache[sp], g, st):
                if len(bx):
                    p4 = pe if use_ens else pw
                    s = cf * (1.0 - w_fo * p4[:, 1]) * (1.0 - w_not * p4[:, 2]) * (1.0 - w_det * fo_ioa)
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
            return float(m95), float(m50)
        v95, v50 = run_e("val", val_st, G_ai, A_ai)
        t95, t50 = run_e("test", test_st, G_ai, A_ai)
        h95, h50 = run_e("test", test_st, G_5h, None)
        o95, o50 = run_e("test", test_st, G_orig, None)
        print(f"  {label:34s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}")
