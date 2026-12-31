"""Exp 14-B: 모델 10개 x 6가지 예측이 함께 찾은 비율까지 써서 채점한다. Val AI 라벨 최고 조합이 여기서 나온다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp14b_60view.py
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
import torchvision.models as M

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
                G_orig.setdefault(p.stem, []).append([(cx-bw/2)*W_IMG, (cy-bh/2)*H_IMG, (cx+bw/2)*W_IMG, (cy+bh/2)*H_IMG])

far = lambda x, y: t.iou(x, t.arr(y)).max(1) if len(y) and len(x) else np.zeros(len(x))

C12 = pickle.load(open(CACHE / "exp12_fp32_cache.pkl", "rb"))
C13 = pickle.load(open(CACHE / "exp13_fp32_cache.pkl", "rb"))
FO_PREDS = pickle.load(open(CACHE / "fo_preds_cache.pkl", "rb"))
val_st, test_st = C12["val_st"], C12["test_st"]
C = {"val": {**C12["val"], **C13["val"]}, "test": {**C12["test"], **C13["test"]}}

print(f"Val 5H photo balance: pos={sum(len(G_5h.get(k,[]))>0 for k in val_st)} / neg={sum(len(G_5h.get(k,[]))==0 for k in val_st)}")
print(f"Test 5H photo balance: pos={sum(len(G_5h.get(k,[]))>0 for k in test_st)} / neg={sum(len(G_5h.get(k,[]))==0 for k in test_st)}")

RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
NEW4 = [
    "exp374_v11_noerase_from361_seed42",
    "exp375_v11_noerase_from362_seed123",
    "exp376_v11_noerase_from363_seed7",
    "exp377_v11_boxprec_from364_seed42",
]
ALL10 = RELABEL1 + NEW4

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1,3,1,1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1,3,1,1)

class DualEffNetV2SLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.efficientnet_v2_s(weights=None); self.backbone.classifier = nn.Identity()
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

swin = DualSwinLab4().to(DEVICE); swin.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/dual_swint_lab4_exp10_fp16.pt", map_location=DEVICE)); swin.eval()
eff = DualEffNetV2SLab4().to(DEVICE); eff.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/dual_effnetv2s_lab4_exp14.pt", map_location=DEVICE)); eff.eval()
m_single = ConvNeXtLab4().to(DEVICE); m_single.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/convnext_lab4_exp3_fp16.pt", map_location=DEVICE)); m_single.eval()
m_duals = []
for sd in (42, 123):
    dm = DualConvNeXtLab4().to(DEVICE); dm.load_state_dict(torch.load(ROOT / f"models/history/kimchi_v11/dual_convnext_lab4_s{sd}_fp16.pt", map_location=DEVICE)); dm.eval(); m_duals.append(dm)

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

def ioa_max(bb, fb, fc):
    if len(bb) == 0 or len(fb) == 0: return np.zeros(len(bb), dtype=np.float32)
    bx_, f_ = bb[:, None, :], fb[None, :, :]
    inter = np.maximum(0.0, np.minimum(bx_[...,2], f_[...,2]) - np.maximum(bx_[...,0], f_[...,0])) * np.maximum(0.0, np.minimum(bx_[...,3], f_[...,3]) - np.maximum(bx_[...,1], f_[...,1]))
    return (inter / np.maximum(1.0, (bx_[...,2]-bx_[...,0])*(bx_[...,3]-bx_[...,1])) * fc[None, :]).max(1).astype(np.float32)

def score_5_verifiers(im_bgr, boxes):
    if len(boxes) == 0: return np.zeros((0, 4), np.float32)
    t96, c96, t112, c112, ls = [], [], [], [], []
    for bx_i in boxes:
        rt, rc, lf = crop_dual_lab(im_bgr, bx_i, sz=96)
        rt2, rc2, _ = crop_dual_lab(im_bgr, bx_i, sz=112)
        t96.append(rt); c96.append(rc); t112.append(rt2); c112.append(rc2); ls.append(lf)
    out = []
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
            pa = (pc + pw + pef) / 3.0
        out.append(pa.float().cpu().numpy())
    return np.concatenate(out, 0)

# Always use ALL 10 MODELS x 6 VIEWS = 60 VIEWS for decoupled agreement!
def compute_all60_agreement(sp, base_preds, iou_match=0.50):
    out = []
    for idx, (bx, cf) in enumerate(base_preds):
        n = len(bx)
        if n == 0:
            out.append(np.zeros((0, 4), np.float32)); continue
        c_std = np.zeros(n, np.float32)
        c_flip = np.zeros(n, np.float32)
        c_zoom = np.zeros(n, np.float32)
        c_new4 = np.zeros(n, np.float32)
        for m in ALL10:
            for vk in ("t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h"):
                vb, vc = C[sp][m][vk][idx]
                if len(vb) == 0: continue
                im = t.iou(bx, vb)
                mc = np.where(im >= iou_match, vc[None, :], 0.0).max(axis=1)
                hit = (mc >= 0.05).astype(np.float32)
                if vk == "t1408_none": c_std += hit
                elif vk.startswith("t1408_"): c_flip += hit
                else: c_zoom += hit
                if m in NEW4: c_new4 += hit
        c_std /= 10.0; c_flip /= 30.0; c_zoom /= 20.0; c_new4 /= 24.0
        out.append(np.stack([c_std, c_flip, c_zoom, c_new4], axis=1))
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

val_foldA = list(range(0, len(val_st), 2))
val_foldB = list(range(1, len(val_st), 2))

ARMS = [
    ("relabel1 + exp374 (7개)", RELABEL1 + [NEW4[0]]),
    ("relabel1 + exp374 + exp376 (8개)", RELABEL1 + [NEW4[0], NEW4[2]]),
    ("relabel1 + exp374..376 (9개, 3-seed NoErase)", RELABEL1 + NEW4[:3]),
]

for arm_name, mlist in ARMS:
    print(f"\n=== EXP 14-B: {arm_name} + ALL-60-VIEW DECOUPLED AGREEMENT + 5-VERIFIER ===", flush=True)
    fv = b.fuse([C["val"][m]["t1408_none"] for m in mlist], 0.70)
    ft = b.fuse([C["test"][m]["t1408_none"] for m in mlist], 0.70)
    ag_v = compute_all60_agreement("val", fv)
    ag_t = compute_all60_agreement("test", ft)
    scored = {}
    for sp, st, fp, ag in [("val", val_st, fv, ag_v), ("test", test_st, ft, ag_t)]:
        items = []
        for k, (bx, cf), ag_i in zip(st, fp, ag):
            keep = cf >= 0.003
            bx, cf, ag_i = bx[keep], cf[keep], ag_i[keep]
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
            pa = score_5_verifiers(im, bx)
            fo_ioa = ioa_max(bx, *FO_PREDS[sp][k])
            items.append((bx, cf, ag_i, pa, fo_ioa))
        scored[sp] = items

    for rname, use_snms, alpha in [
        ("5-Ver Veto only (alpha=0.0)", False, 0.0),
        ("5-Ver + ALL-60-View Agree(0.50)", False, 0.50),
        ("5-Ver + ALL-60-View Agree(0.70)", False, 0.70),
        ("5-Ver + ALL-60-View Agree(0.85)", False, 0.85),
        ("5-Ver + ALL-60-View Agree(0.70) + SoftNMS", True, 0.70),
        ("5-Ver + ALL-60-View Agree(0.85) + SoftNMS", True, 0.85),
    ]:
        def build_q(sp, st, G_map, ignore_map):
            g = [t.arr(G_map.get(k, [])) for k in st]
            Q = []
            for (bx, cf, ag_i, pa, fo), gg, k in zip(scored[sp], g, st):
                if len(bx):
                    ag_all = (10*ag_i[:,0] + 30*ag_i[:,1] + 20*ag_i[:,2]) / 60.0
                    s = cf * ((1.0 - alpha) + alpha * ag_all) * (1-0.9*pa[:,1])*(1-0.8*pa[:,2])*(1-0.7*fo)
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
