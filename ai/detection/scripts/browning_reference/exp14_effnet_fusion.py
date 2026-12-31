"""Exp 14: EfficientNetV2-S 확인 모델을 학습하고 확인 모델 5개로 채점한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp14_effnet_fusion.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import pickle
import random
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as M
def roc_auc_score(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(cmp.mean())

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/yolo_v10_cache/browning_reference"  # Git 에 없음. 처음에 만들어진다
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

m106 = load("m106", "106_train_relabel_v11.py")
t = m106.t
b = t.b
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

far = lambda x, y: t.iou(x, t.arr(y)).max(1) if len(y) and len(x) else np.zeros(len(x))

def eval_preds(st, preds, G_map, ignore_map=None, idx=None):
    g = [t.arr(G_map.get(k, [])) for k in st]
    Q = []
    for (x, c), gg, k in zip(preds, g, st):
        if ignore_map is not None and len(x) and len(ignore_map.get(k, [])):
            d = (far(x, ignore_map[k]) > 0.1) & (far(x, gg) < 0.5)
            Q.append((x[~d], c[~d]))
        else:
            Q.append((x, c))
    m95, m50 = b.ap(b.hits(Q, g), Q, g, idx=idx)
    return float(m95), float(m50)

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
    in_m = in_lab.mean(axis=(0, 1)); rg_m = np.median(cc_lab.reshape(-1, 3), axis=0); d = in_m - rg_m
    lab_f = np.array([
        in_m[0]/255.0, in_m[1]/255.0, in_m[2]/255.0,
        d[0]/50.0, d[1]/30.0, d[2]/30.0, float(np.linalg.norm(d))/50.0,
        (float(np.percentile(in_lab[:,:,0],10))-float(rg_m[0]))/50.0,
        (float(np.percentile(in_lab[:,:,1],90))-float(rg_m[1]))/30.0,
        (float(np.percentile(in_lab[:,:,2],90))-float(rg_m[2]))/30.0,
        np.log1p(bw)/6.0, np.log1p(bh)/6.0,
    ], dtype=np.float32)
    return rgb_t, rgb_c, lab_f

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1,3,1,1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1,3,1,1)

class DualEffNetV2SLab4(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        w = M.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        self.backbone = M.efficientnet_v2_s(weights=w)
        self.backbone.classifier = nn.Identity()
        self.head = nn.Sequential(nn.Linear(1280*2+12, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 4))
    def forward(self, xt, xc, lab):
        return self.head(torch.cat([self.backbone((xt-MEAN)/STD), self.backbone((xc-MEAN)/STD), lab], 1))

class DualSwinLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.swin_t(weights=None); self.backbone.head = nn.Identity()
        self.head = nn.Sequential(nn.Linear(768*2+12, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 4))
    def forward(self, xt, xc, lab):
        return self.head(torch.cat([self.backbone((xt-MEAN)/STD), self.backbone((xc-MEAN)/STD), lab], 1))

class ConvNeXtLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=None); self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        self.head = nn.Sequential(nn.Linear(768+12, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 4))
    def forward(self, x, lab):
        return self.head(torch.cat([self.backbone((x-MEAN)/STD), lab], 1))

class DualConvNeXtLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=None); self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        self.head = nn.Sequential(nn.Linear(768*2+12, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 4))
    def forward(self, xt, xc, lab):
        return self.head(torch.cat([self.backbone((xt-MEAN)/STD), self.backbone((xc-MEAN)/STD), lab], 1))

# === PART A: Train DualEffNetV2S_Lab4 (112x112 Dual-Crop) ===
eff_pt = ROOT / "models/history/kimchi_v11/dual_effnetv2s_lab4_exp14.pt"
if not eff_pt.exists():
    t0 = time.time()
    print("=== PART A: Building 112x112 Dual-Crop Train dataset & Training DualEffNetV2S_Lab4 ===", flush=True)
    RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
    tr_st, P_tr = pickle.load(open(b.CACHE / "relabel6_train.pkl", "rb"))
    tr_models = [m for m in RELABEL1 if m in P_tr] or list(P_tr.keys())
    fused_tr = b.fuse([P_tr[m] for m in tr_models], 0.7)
    rng = random.Random(2026)
    t_imgs, c_imgs, labs_tr, cls_tr = [], [], [], []
    for k, (bx, cf) in zip(tr_st, fused_tr):
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/train/{k}.jpg"))
        for bx_g in G_ai.get(k, []):
            rt, rc, lf = crop_dual_lab(im, bx_g, sz=112)
            t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(0)
        fos = [bx_f for bx_f in FO_tr.get(k, []) if max(bx_f[2]-bx_f[0], bx_f[3]-bx_f[1]) < 400]
        for bx_f in rng.sample(fos, min(4, len(fos))):
            rt, rc, lf = crop_dual_lab(im, bx_f, sz=112)
            t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(1)
        for bx_n in N_hard.get(k, []):
            rt, rc, lf = crop_dual_lab(im, bx_n, sz=112)
            t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(2)
        keep = cf >= 0.05
        bx_k = bx[keep]
        if len(bx_k):
            g, a, fo_ov = far(bx_k, G_ai.get(k, [])), far(bx_k, A_ai.get(k, [])), far(bx_k, FO_tr.get(k, []))
            for idx in np.where((g < 0.1) & (a < 0.1) & (fo_ov >= 0.2))[0][:2]:
                rt, rc, lf = crop_dual_lab(im, bx_k[idx], sz=112)
                t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(1)
            for idx in np.where((g < 0.1) & (a < 0.1) & (fo_ov < 0.1))[0][:4]:
                rt, rc, lf = crop_dual_lab(im, bx_k[idx], sz=112)
                t_imgs.append(rt); c_imgs.append(rc); labs_tr.append(lf); cls_tr.append(3)
    t_imgs, c_imgs = np.stack(t_imgs), np.stack(c_imgs)
    labs_tr, cls_tr = np.stack(labs_tr), np.array(cls_tr, dtype=np.int64)
    print(f"EffNetV2-S Train dataset: {len(cls_tr)} samples, counts={[int((cls_tr==i).sum()) for i in range(4)]}", flush=True)

    class DualDS(Dataset):
        def __init__(self, ti, ci, lb, ys): self.ti, self.ci, self.lb, self.ys = ti, ci, lb, ys
        def __len__(self): return len(self.ti)
        def __getitem__(self, i):
            a, c = self.ti[i].copy(), self.ci[i].copy()
            if random.random() < 0.5: a, c = a[:, ::-1].copy(), c[:, ::-1].copy()
            if random.random() < 0.5: a, c = a[::-1, :].copy(), c[::-1, :].copy()
            if random.random() < 0.5:
                k = random.randint(1, 3)
                a, c = np.rot90(a, k).copy(), np.rot90(c, k).copy()
            if random.random() < 0.5:
                g = random.uniform(0.85, 1.15)
                a = np.clip(a.astype(np.float32) * g, 0, 255).astype(np.uint8)
                c = np.clip(c.astype(np.float32) * g, 0, 255).astype(np.uint8)
            return (torch.from_numpy(a.transpose(2,0,1)).float()/255.0,
                    torch.from_numpy(c.transpose(2,0,1)).float()/255.0,
                    torch.from_numpy(self.lb[i]), self.ys[i])

    torch.manual_seed(2026); np.random.seed(2026); random.seed(2026)
    dl = DataLoader(DualDS(t_imgs, c_imgs, labs_tr, cls_tr), batch_size=32, shuffle=True, num_workers=0, drop_last=True)
    eff = DualEffNetV2SLab4(pretrained=True).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": eff.backbone.parameters(), "lr": 1.2e-4},
        {"params": eff.head.parameters(), "lr": 1e-3},
    ], weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=14)
    cw = torch.tensor([1.0, 1.3, 1.3, 1.0], device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda")
    for ep in range(14):
        eff.train(); tl, cor, tot = 0.0, 0, 0
        for xt, xc, lb, y in dl:
            xt, xc, lb, y = xt.to(DEVICE), xc.to(DEVICE), lb.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                out = eff(xt, xc, lb); loss = crit(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); cor += (out.argmax(1) == y).sum().item(); tot += len(y)
        sch.step()
        if (ep + 1) in (1, 7, 14):
            print(f"  EffNetV2-S ep {ep+1:2d}/14 | loss={tl/tot:.4f} | acc={cor/tot:.4f}", flush=True)
    torch.save(eff.state_dict(), eff_pt)
    del eff, opt, dl, t_imgs, c_imgs; torch.cuda.empty_cache()
    print(f"Saved {eff_pt} in {(time.time()-t0)/60:.1f} min", flush=True)

# === PART B: Load All 10 FP32 6-View Detectors ===
C12 = pickle.load(open(CACHE / "exp12_fp32_cache.pkl", "rb"))
C13 = pickle.load(open(CACHE / "exp13_fp32_cache.pkl", "rb"))
FO_PREDS = pickle.load(open(CACHE / "fo_preds_cache.pkl", "rb"))
val_st, test_st = C12["val_st"], C12["test_st"]

C = {"val": {**C12["val"], **C13["val"]}, "test": {**C12["test"], **C13["test"]}}
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
NEW4 = [
    "exp374_v11_noerase_from361_seed42",
    "exp375_v11_noerase_from362_seed123",
    "exp376_v11_noerase_from363_seed7",
    "exp377_v11_boxprec_from364_seed42",
]
ALL10 = RELABEL1 + NEW4

print("\n=== PART B1: INDIVIDUAL NEW MODELS (t1408_none FP32) ===", flush=True)
for m in ["exp361_v11_relabel_from333_seed42", "exp362_v11_relabel_from335_seed123",
          "exp363_v11_relabel_from336_seed7", "exp364_v11_relabel_from337_seed42"] + NEW4:
    v95, v50 = eval_preds(val_st, C["val"][m]["t1408_none"], G_ai, A_ai)
    t95, t50 = eval_preds(test_st, C["test"][m]["t1408_none"], G_ai, A_ai)
    h95, h50 = eval_preds(test_st, C["test"][m]["t1408_none"], G_5h, None)
    o95, o50 = eval_preds(test_st, C["test"][m]["t1408_none"], G_orig, None)
    print(f"  {m:38s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)

print("\n=== PART B2: PROGRESSIVE DETECTOR FUSION (RAW, NO VERIFIER) ===", flush=True)
arms = [
    ("relabel1 (6개)", RELABEL1, 0.70),
    ("relabel1 + exp374 (7개)", RELABEL1 + NEW4[:1], 0.70),
    ("relabel1 + exp374..376 (9개, 3-seed NoErase)", RELABEL1 + NEW4[:3], 0.70),
    ("relabel1 + exp374..377 (10개, +BoxPrec)", ALL10, 0.70),
    ("relabel1 + exp374..377 (10개, iou=0.65)", ALL10, 0.65),
    ("relabel1 + exp374..377 (10개, iou=0.75)", ALL10, 0.75),
    ("NoErase+BoxPrec ONLY (4개)", NEW4, 0.70),
    ("relabel1(1x) + NEW4(2x weight, 14 slots)", RELABEL1 + NEW4 + NEW4, 0.70),
]
fused_arms = {}
best_arm_name, best_arm_v = None, -1.0
for name, mlist, iou_t in arms:
    fv = b.fuse([C["val"][m]["t1408_none"] for m in mlist], iou_t)
    ft = b.fuse([C["test"][m]["t1408_none"] for m in mlist], iou_t)
    v95, v50 = eval_preds(val_st, fv, G_ai, A_ai)
    t95, t50 = eval_preds(test_st, ft, G_ai, A_ai)
    h95, h50 = eval_preds(test_st, ft, G_5h, None)
    o95, o50 = eval_preds(test_st, ft, G_orig, None)
    print(f"  {name:46s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)
    fused_arms[name] = (fv, ft, mlist)
    if v95 > best_arm_v:
        best_arm_v = v95; best_arm_name = name

print(f"\n>>> Best Raw Detector Arm (strictly by Val AI): {best_arm_name} (Val AI={best_arm_v:.4f})", flush=True)

# === PART C: Load ALL 5 Verifiers (Swin-T + 3x ConvNeXt + EffNetV2-S 112px) ===
swin = DualSwinLab4().to(DEVICE); swin.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/dual_swint_lab4_exp10_fp16.pt", map_location=DEVICE)); swin.eval()
eff = DualEffNetV2SLab4().to(DEVICE); eff.load_state_dict(torch.load(eff_pt, map_location=DEVICE)); eff.eval()
m_single = ConvNeXtLab4().to(DEVICE); m_single.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/convnext_lab4_exp3_fp16.pt", map_location=DEVICE)); m_single.eval()
m_duals = []
for sd in (42, 123):
    dm = DualConvNeXtLab4().to(DEVICE); dm.load_state_dict(torch.load(ROOT / f"models/history/kimchi_v11/dual_convnext_lab4_s{sd}_fp16.pt", map_location=DEVICE)); dm.eval(); m_duals.append(dm)

def ioa_max(bb, fb, fc):
    if len(bb) == 0 or len(fb) == 0: return np.zeros(len(bb), dtype=np.float32)
    bx_, f_ = bb[:, None, :], fb[None, :, :]
    inter = np.maximum(0.0, np.minimum(bx_[...,2], f_[...,2]) - np.maximum(bx_[...,0], f_[...,0])) * np.maximum(0.0, np.minimum(bx_[...,3], f_[...,3]) - np.maximum(bx_[...,1], f_[...,1]))
    return (inter / np.maximum(1.0, (bx_[...,2]-bx_[...,0])*(bx_[...,3]-bx_[...,1])) * fc[None, :]).max(1).astype(np.float32)

def score_5_verifiers(im_bgr, boxes):
    if len(boxes) == 0:
        z = np.zeros((0, 4), np.float32)
        return z, z, z, z
    t96, c96, t112, c112, ls = [], [], [], [], []
    for bx_i in boxes:
        rt, rc, lf = crop_dual_lab(im_bgr, bx_i, sz=96)
        rt2, rc2, _ = crop_dual_lab(im_bgr, bx_i, sz=112)
        t96.append(rt); c96.append(rc); t112.append(rt2); c112.append(rc2); ls.append(lf)
    p_swin, p_eff, p_cnn, p_all5 = [], [], [], []
    for i in range(0, len(t96), 64):
        xt = torch.from_numpy(np.stack(t96[i:i+64]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
        xc = torch.from_numpy(np.stack(c96[i:i+64]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
        xt2 = torch.from_numpy(np.stack(t112[i:i+64]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
        xc2 = torch.from_numpy(np.stack(c112[i:i+64]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
        lb = torch.from_numpy(np.stack(ls[i:i+64])).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            pw = 0.5 * (torch.softmax(swin(xt, xc, lb), 1) + torch.softmax(swin(torch.flip(xt,[3]), torch.flip(xc,[3]), lb), 1))
            pef = 0.5 * (torch.softmax(eff(xt2, xc2, lb), 1) + torch.softmax(eff(torch.flip(xt2,[3]), torch.flip(xc2,[3]), lb), 1))
            ps = 0.5 * (torch.softmax(m_single(xt, lb), 1) + torch.softmax(m_single(torch.flip(xt,[3]), lb), 1))
            pd = sum(0.5 * (torch.softmax(dm(xt, xc, lb), 1) + torch.softmax(dm(torch.flip(xt,[3]), torch.flip(xc,[3]), lb), 1)) for dm in m_duals)
            pc = (ps + pd) / 3.0
            pa = (pc + pw + pef) / 3.0   # Equal 1/3 weight per architecture family (CNN : ViT : MBConv)
        p_swin.append(pw.float().cpu().numpy())
        p_eff.append(pef.float().cpu().numpy())
        p_cnn.append(pc.float().cpu().numpy())
        p_all5.append(pa.float().cpu().numpy())
    return np.concatenate(p_swin, 0), np.concatenate(p_eff, 0), np.concatenate(p_cnn, 0), np.concatenate(p_all5, 0)

def compute_60view_agreement(sp, base_preds, mlist, iou_match=0.50):
    uniq_m = list(dict.fromkeys(mlist))
    out = []
    for idx, (bx, cf) in enumerate(base_preds):
        n = len(bx)
        if n == 0:
            out.append(np.zeros((0, 3), np.float32)); continue
        c_std = np.zeros(n, np.float32)
        c_flip = np.zeros(n, np.float32)
        c_zoom = np.zeros(n, np.float32)
        for m in uniq_m:
            for vk in ("t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h"):
                vb, vc = C[sp][m][vk][idx]
                if len(vb) == 0: continue
                im = t.iou(bx, vb)
                mc = np.where(im >= iou_match, vc[None, :], 0.0).max(axis=1)
                hit = (mc >= 0.05).astype(np.float32)
                if vk == "t1408_none": c_std += hit
                elif vk.startswith("t1408_"): c_flip += hit
                else: c_zoom += hit
        c_std /= len(uniq_m); c_flip /= (len(uniq_m)*3); c_zoom /= (len(uniq_m)*2)
        out.append(np.stack([c_std, c_flip, c_zoom], axis=1))
    return out

def soft_nms_decay(bx, sc, iou_thr=0.55, decay=0.35):
    if len(bx) <= 1: return bx, sc
    o = np.argsort(-sc)
    bx, sc = bx[o].copy(), sc[o].copy()
    for i in range(len(bx)):
        if i + 1 >= len(bx): break
        u = t.iou(bx[i:i+1], bx[i+1:])[0]
        dup = u >= iou_thr
        if dup.any():
            sc[i+1:][dup] *= decay
    o2 = np.argsort(-sc)
    return bx[o2], sc[o2]

# Evaluate top 2 detector arms (best_arm_name and 10-model ALL10)
eval_arms = list(dict.fromkeys([best_arm_name, "relabel1 + exp374..377 (10개, +BoxPrec)", "relabel1(1x) + NEW4(2x weight, 14 slots)"]))
val_foldA = list(range(0, len(val_st), 2))
val_foldB = list(range(1, len(val_st), 2))

best_ultimate = None
for arm_name in eval_arms:
    fv, ft, mlist = fused_arms[arm_name]
    print(f"\n=== PART C: TRIPLE-ARCH 5-VERIFIER + 60-VIEW AGREEMENT ON [{arm_name}] ===", flush=True)
    ag_v = compute_60view_agreement("val", fv, mlist)
    ag_t = compute_60view_agreement("test", ft, mlist)
    scored = {}
    for sp, st, fp, ag in [("val", val_st, fv, ag_v), ("test", test_st, ft, ag_t)]:
        items = []
        for k, (bx, cf), ag_i in zip(st, fp, ag):
            keep = cf >= 0.003
            bx, cf, ag_i = bx[keep], cf[keep], ag_i[keep]
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
            pw, pef, pc, pa = score_5_verifiers(im, bx)
            fo_ioa = ioa_max(bx, *FO_PREDS[sp][k])
            items.append((bx, cf, ag_i, pw, pef, pc, pa, fo_ioa))
        scored[sp] = items

    recipes = [
        ("Raw (no veto)", False, lambda cf, ag, pw, pef, pc, pa, fo: cf),
        ("Swin-T ViT + FO-Det Veto", False, lambda cf, ag, pw, pef, pc, pa, fo: cf * (1-0.9*pw[:,1])*(1-0.8*pw[:,2])*(1-0.7*fo)),
        ("EffNetV2-S (112px) + FO-Det Veto", False, lambda cf, ag, pw, pef, pc, pa, fo: cf * (1-0.9*pef[:,1])*(1-0.8*pef[:,2])*(1-0.7*fo)),
        ("Triple-Arch 5-Verifier + FO-Det Veto", False, lambda cf, ag, pw, pef, pc, pa, fo: cf * (1-0.9*pa[:,1])*(1-0.8*pa[:,2])*(1-0.7*fo)),
        ("Triple-Arch 5-Ver (strong 0.95/0.85/0.75)", False, lambda cf, ag, pw, pef, pc, pa, fo: cf * (1-0.95*pa[:,1])*(1-0.85*pa[:,2])*(1-0.75*fo)),
        ("Triple-Arch 5-Ver + 60-View Agree(0.35)", False, lambda cf, ag, pw, pef, pc, pa, fo: cf * (0.65 + 0.35*ag.mean(1)) * (1-0.9*pa[:,1])*(1-0.8*pa[:,2])*(1-0.7*fo)),
        ("Triple-Arch 5-Ver + 60-View Agree(0.50)", False, lambda cf, ag, pw, pef, pc, pa, fo: cf * (0.50 + 0.50*ag.mean(1)) * (1-0.9*pa[:,1])*(1-0.8*pa[:,2])*(1-0.7*fo)),
        ("Triple-Arch 5-Ver + 60-View(0.5) + SoftNMS", True, lambda cf, ag, pw, pef, pc, pa, fo: cf * (0.50 + 0.50*ag.mean(1)) * (1-0.9*pa[:,1])*(1-0.8*pa[:,2])*(1-0.7*fo)),
        ("Triple-Arch 5-Ver + SoftNMS only", True, lambda cf, ag, pw, pef, pc, pa, fo: cf * (1-0.9*pa[:,1])*(1-0.8*pa[:,2])*(1-0.7*fo)),
    ]
    for rname, use_snms, fn in recipes:
        def build_q(sp, st, G_map, ignore_map):
            g = [t.arr(G_map.get(k, [])) for k in st]
            Q = []
            for (bx, cf, ag_i, pw, pef, pc, pa, fo), gg, k in zip(scored[sp], g, st):
                if len(bx):
                    s = fn(cf, ag_i, pw, pef, pc, pa, fo)
                    bx_c, s_c = soft_nms_decay(bx, s, 0.55, 0.35) if use_snms else (bx, s)
                    if ignore_map is not None and len(ignore_map.get(k, [])):
                        d = (far(bx_c, ignore_map[k]) > 0.1) & (far(bx_c, gg) < 0.5)
                        bx_u, s_u = bx_c[~d], s_c[~d]
                    else:
                        bx_u, s_u = bx_c, s_c
                    o = np.argsort(-s_u)
                    Q.append((bx_u[o], s_u[o]))
                else:
                    Q.append((bx, cf))
            return Q, g
        Qv, gv = build_q("val", val_st, G_ai, A_ai)
        hv = b.hits(Qv, gv)
        v95, v50 = b.ap(hv, Qv, gv)
        vA, _ = b.ap(hv, Qv, gv, idx=val_foldA)
        vB, _ = b.ap(hv, Qv, gv, idx=val_foldB)
        Qt, gt = build_q("test", test_st, G_ai, A_ai)
        t95, t50 = b.ap(b.hits(Qt, gt), Qt, gt)
        Qh, gh = build_q("test", test_st, G_5h, None)
        h95, h50 = b.ap(b.hits(Qh, gh), Qh, gh)
        Qo, go = build_q("test", test_st, G_orig, None)
        o95, o50 = b.ap(b.hits(Qo, go), Qo, go)
        print(f"  {rname:44s} | ValAI={v95:.4f}/{v50:.4f} (A={vA:.4f},B={vB:.4f}) | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)
        if best_ultimate is None or v95 > best_ultimate[0]:
            best_ultimate = (v95, v50, t95, t50, h95, h50, o95, o50, arm_name, rname, Qt, gt)

# === PART D: ALL_40 (ALL_36 + exp374..377) for Test 5-Human & Photo-Level AUROC ===
print("\n=== PART D: ALL_40 (36 cached + 4 new NoErase/BoxPrec) + TRIPLE-ARCH 5-VERIFIER ===", flush=True)
_, PV_old = t.predict("val")
_, PT_old = t.predict("test")
common_36 = [m for m in PV_old if m in PT_old]
# Check ALL_36 + NEW4
pv_40 = [PV_old[m] for m in common_36] + [C["val"][m]["t1408_none"] for m in NEW4]
pt_40 = [PT_old[m] for m in common_36] + [C["test"][m]["t1408_none"] for m in NEW4]
f40_v = b.fuse(pv_40, 0.70)
f40_t = b.fuse(pt_40, 0.70)

for label, use_veto in [("ALL_40 raw", False), ("ALL_40 + Triple-Arch 5-Verifier + FO-Det Veto", True)]:
    Qv, Qt = [], []
    for sp, st, fp, Qout in [("val", val_st, f40_v, Qv), ("test", test_st, f40_t, Qt)]:
        for k, (bx, cf) in zip(st, fp):
            keep = cf >= 0.003
            bx, cf = bx[keep], cf[keep]
            if use_veto and len(bx):
                im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
                _, _, _, pa = score_5_verifiers(im, bx)
                fo_ioa = ioa_max(bx, *FO_PREDS[sp][k])
                s = cf * (1-0.9*pa[:,1])*(1-0.8*pa[:,2])*(1-0.7*fo_ioa)
            else:
                s = cf
            o = np.argsort(-s)
            Qout.append((bx[o], s[o]))
    v95, v50 = eval_preds(val_st, Qv, G_ai, A_ai)
    t95, t50 = eval_preds(test_st, Qt, G_ai, A_ai)
    h95, h50 = eval_preds(test_st, Qt, G_5h, None)
    o95, o50 = eval_preds(test_st, Qt, G_orig, None)
    # Photo AUROC on Test 5H (76 pos / 5 neg) & Val 5H
    y_t5h = [1 if len(G_5h.get(k, [])) > 0 else 0 for k in test_st]
    s_t5h = [float(c[0]) if len(c) else 0.0 for _, c in Qt]
    auc_t5h = roc_auc_score(y_t5h, s_t5h)
    y_v5h = [1 if len(G_5h.get(k, [])) > 0 else 0 for k in val_st]
    s_v5h = [float(c[0]) if len(c) else 0.0 for _, c in Qv]
    auc_v5h = roc_auc_score(y_v5h, s_v5h)
    print(f"  {label:48s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f} | PhotoAUC Val={auc_v5h:.4f} Test={auc_t5h:.4f}", flush=True)

# === PART E: Post-Ultimate Error Analysis ===
v95, v50, t95, t50, h95, h50, o95, o50, b_arm, b_rec, Qt_best, gt_best = best_ultimate
print(f"\n=== FINAL CHAMPION (SELECTED STRICTLY BY VAL AI) ===")
print(f"  Arm: {b_arm}")
print(f"  Recipe: {b_rec}")
print(f"  Val AI  = {v95:.4f} / {v50:.4f}")
print(f"  Test AI = {t95:.4f} / {t50:.4f}")
print(f"  Test 5H = {h95:.4f} / {h50:.4f}")
print(f"  TestOrig= {o95:.4f} / {o50:.4f}")

# Check Precision/Recall at conf=0.20, 0.25, 0.30, 0.35 on Test AI
for thr in (0.15, 0.20, 0.25, 0.30, 0.35):
    K = [(x[c >= thr], c[c >= thr]) for x, c in Qt_best]
    hs = b.hits(K, gt_best)
    tp = sum(int(h[:, 0].sum()) for h in hs)
    pred_n = sum(len(x) for x, _ in K)
    gt_n = sum(len(g) for g in gt_best)
    prec = tp / max(1, pred_n); rec = tp / max(1, gt_n)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    print(f"  Test AI @ thr={thr:.2f}: TP={tp}/{gt_n} (Recall={rec*100:.1f}%), FP={pred_n-tp} (Prec={prec*100:.1f}%), F1={f1*100:.1f}%", flush=True)
