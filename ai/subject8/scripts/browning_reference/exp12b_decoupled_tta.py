"""Exp 12-B: 박스 위치는 그대로 두고, 여러 방향에서 함께 찾은 비율만 점수에 곱한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp12b_decoupled_tta.py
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

C = pickle.load(open(CACHE / "exp12_fp32_cache.pkl", "rb"))
FO_PREDS = pickle.load(open(CACHE / "fo_preds_cache.pkl", "rb"))
val_st, test_st = C["val_st"], C["test_st"]
ALL7 = list(C["val"].keys())

# Ground truths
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

def eval_preds(st, preds, G_map, ignore_map=None):
    g = [t.arr(G_map.get(k, [])) for k in st]
    Q = []
    for (x, c), gg, k in zip(preds, g, st):
        if ignore_map is not None and len(x) and len(ignore_map.get(k, [])):
            d = (far(x, ignore_map[k]) > 0.1) & (far(x, gg) < 0.5)
            Q.append((x[~d], c[~d]))
        else:
            Q.append((x, c))
    m95, m50 = b.ap(b.hits(Q, g), Q, g)
    return float(m95), float(m50)

# Base crisp boxes: 7 models t1408_none WBF
base_v = b.fuse([C["val"][m]["t1408_none"] for m in ALL7], 0.70)
base_t = b.fuse([C["test"][m]["t1408_none"] for m in ALL7], 0.70)

# Compute multi-view consensus scores for EVERY base box!
# For each base box, check max IoU match (>= iou_match) in each of the 42 views!
def compute_multiview_features(sp, base_preds, iou_match=0.50):
    feats = []
    for idx, (bx, cf) in enumerate(base_preds):
        n = len(bx)
        if n == 0:
            feats.append((bx, cf, np.zeros((0, 6), np.float32)))
            continue
        # Per view-group mean conf (power 1.0 and power 0.7) and detection fraction
        s_std = np.zeros(n, np.float32)
        s_flip = np.zeros(n, np.float32)
        s_zoom = np.zeros(n, np.float32)
        s_flip_p = np.zeros(n, np.float32)
        s_zoom_p = np.zeros(n, np.float32)
        cnt_all = np.zeros(n, np.float32)
        for m in ALL7:
            for vk in ("t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h"):
                vb, vc = C[sp][m][vk][idx]
                if len(vb) == 0:
                    continue
                im = t.iou(bx, vb)  # (n, len(vb))
                # Best matching conf among boxes with IoU >= iou_match
                mask = im >= iou_match
                mc = np.where(mask, vc[None, :], 0.0).max(axis=1)
                if vk == "t1408_none":
                    s_std += mc
                elif vk.startswith("t1408_"):
                    s_flip += mc
                    s_flip_p += np.power(mc, 0.7)
                else:
                    s_zoom += mc
                    s_zoom_p += np.power(mc, 0.7)
                cnt_all += (mc >= 0.05).astype(np.float32)
        s_std /= len(ALL7)
        s_flip /= (len(ALL7) * 3)
        s_zoom /= (len(ALL7) * 2)
        s_flip_p /= (len(ALL7) * 3)
        s_zoom_p /= (len(ALL7) * 2)
        cnt_all /= (len(ALL7) * 6)
        feats.append((bx, cf, np.stack([s_std, s_flip, s_zoom, s_flip_p, s_zoom_p, cnt_all], axis=1)))
    return feats

print("Computing decoupled 42-view consensus features on Val & Test...", flush=True)
fv_mv = compute_multiview_features("val", base_v, iou_match=0.50)
ft_mv = compute_multiview_features("test", base_t, iou_match=0.50)

print("\n=== PART 1: DECOUPLED MULTI-VIEW RESCORING (NO VERIFIER YET) ===", flush=True)
for label, fn in [
    ("Base t1408_none only", lambda cf, f: cf),
    ("0.7*base + 0.3*flip", lambda cf, f: 0.7*cf + 0.3*f[:,1]),
    ("0.5*base + 0.5*flip", lambda cf, f: 0.5*cf + 0.5*f[:,1]),
    ("0.6*base + 0.25*flip + 0.15*zoom", lambda cf, f: 0.6*cf + 0.25*f[:,1] + 0.15*f[:,2]),
    ("0.5*base + 0.3*flip + 0.2*zoom", lambda cf, f: 0.5*cf + 0.3*f[:,1] + 0.2*f[:,2]),
    ("0.4*base + 0.4*flip + 0.2*zoom", lambda cf, f: 0.4*cf + 0.4*f[:,1] + 0.2*f[:,2]),
    ("0.3*base + 0.4*flip + 0.3*zoom", lambda cf, f: 0.3*cf + 0.4*f[:,1] + 0.3*f[:,2]),
    ("0.5*base + 0.3*flip_p07 + 0.2*zoom_p07", lambda cf, f: 0.5*cf + 0.3*f[:,3] + 0.2*f[:,4]),
    ("geom: base^0.5 * flip^0.3 * zoom^0.2", lambda cf, f: (cf+1e-4)**0.5 * (f[:,1]+1e-4)**0.3 * (f[:,2]+1e-4)**0.2),
    ("geom: base^0.6 * (0.6*flip+0.4*zoom)^0.4", lambda cf, f: (cf+1e-4)**0.6 * (0.6*f[:,1]+0.4*f[:,2]+1e-4)**0.4),
    ("base * (0.5 + 0.5*cnt_all)", lambda cf, f: cf * (0.5 + 0.5*f[:,5])),
]:
    pv = [(bx, fn(cf, f)) for bx, cf, f in fv_mv]
    pt = [(bx, fn(cf, f)) for bx, cf, f in ft_mv]
    pv = [(bx[np.argsort(-c)], c[np.argsort(-c)]) for bx, c in pv]
    pt = [(bx[np.argsort(-c)], c[np.argsort(-c)]) for bx, c in pt]
    v95, v50 = eval_preds(val_st, pv, G_ai, A_ai)
    t95, t50 = eval_preds(test_st, pt, G_ai, A_ai)
    h95, h50 = eval_preds(test_st, pt, G_5h, None)
    o95, o50 = eval_preds(test_st, pt, G_orig, None)
    print(f"  {label:42s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)

# Now combine with Swin-T + ConvNeXt 4-Verifier + FO-Det Soft-Veto!
print("\nLoading 4-Verifier (Swin-T + 3x ConvNeXt)...", flush=True)
def ioa_max(bb, fb, fc):
    if len(bb) == 0 or len(fb) == 0: return np.zeros(len(bb), dtype=np.float32)
    bx_, f_ = bb[:, None, :], fb[None, :, :]
    inter = np.maximum(0.0, np.minimum(bx_[...,2], f_[...,2]) - np.maximum(bx_[...,0], f_[...,0])) * np.maximum(0.0, np.minimum(bx_[...,3], f_[...,3]) - np.maximum(bx_[...,1], f_[...,1]))
    return (inter / np.maximum(1.0, (bx_[...,2]-bx_[...,0])*(bx_[...,3]-bx_[...,1])) * fc[None, :]).max(1).astype(np.float32)

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1,3,1,1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1,3,1,1)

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
m_single = ConvNeXtLab4().to(DEVICE); m_single.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/convnext_lab4_exp3_fp16.pt", map_location=DEVICE)); m_single.eval()
m_duals = []
for sd in (42, 123):
    dm = DualConvNeXtLab4().to(DEVICE); dm.load_state_dict(torch.load(ROOT / f"models/history/kimchi_v11/dual_convnext_lab4_s{sd}_fp16.pt", map_location=DEVICE)); dm.eval(); m_duals.append(dm)

def crop_dual_lab(im_bgr, box):
    H, W = im_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    ht = max(32, int(max(bw, bh) * 1.05))
    tc = im_bgr[max(0, int(cy-ht)):min(H, int(cy+ht)), max(0, int(cx-ht)):min(W, int(cx+ht))]
    if tc.size == 0: tc = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb_t = cv2.resize(cv2.cvtColor(tc, cv2.COLOR_BGR2RGB), (96, 96))
    hc = max(96, int(max(bw, bh) * 2.8))
    cc = im_bgr[max(0, int(cy-hc)):min(H, int(cy+hc)), max(0, int(cx-hc)):min(W, int(cx+hc))]
    if cc.size == 0: cc = np.zeros((96, 96, 3), dtype=np.uint8)
    rgb_c = cv2.resize(cv2.cvtColor(cc, cv2.COLOR_BGR2RGB), (96, 96))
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

def score_all_verifiers(im_bgr, boxes):
    if len(boxes) == 0: return np.zeros((0,4),np.float32), np.zeros((0,4),np.float32)
    ts, cs, ls = [], [], []
    for bx_i in boxes:
        rt, rc, lf = crop_dual_lab(im_bgr, bx_i)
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

scored = {}
for sp, st, fmv in [("val", val_st, fv_mv), ("test", test_st, ft_mv)]:
    items = []
    for k, (bx, cf, mv) in zip(st, fmv):
        keep = (cf >= 0.003) | (mv[:, 1] >= 0.02)
        bx, cf, mv = bx[keep], cf[keep], mv[keep]
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
        pw, pe = score_all_verifiers(im, bx)
        fo_ioa = ioa_max(bx, *FO_PREDS[sp][k])
        items.append((bx, cf, mv, pw, pe, fo_ioa))
    scored[sp] = items

print("\n=== PART 2: DECOUPLED 42-VIEW + 4-VERIFIER + FO-DET SOFT-VETO ===", flush=True)
for label, fn in [
    ("Base + Swin-T Veto", lambda cf, mv, pw, pe, fo: cf * (1-0.9*pw[:,1])*(1-0.8*pw[:,2])*(1-0.7*fo)),
    ("Base + 4-Ver Veto", lambda cf, mv, pw, pe, fo: cf * (1-0.9*pe[:,1])*(1-0.8*pe[:,2])*(1-0.7*fo)),
    ("Decoupled(0.5b+0.3f+0.2z) + Swin-T Veto", lambda cf, mv, pw, pe, fo: (0.5*cf+0.3*mv[:,1]+0.2*mv[:,2]) * (1-0.9*pw[:,1])*(1-0.8*pw[:,2])*(1-0.7*fo)),
    ("Decoupled(0.5b+0.3f+0.2z) + 4-Ver Veto", lambda cf, mv, pw, pe, fo: (0.5*cf+0.3*mv[:,1]+0.2*mv[:,2]) * (1-0.9*pe[:,1])*(1-0.8*pe[:,2])*(1-0.7*fo)),
    ("Decoupled(0.4b+0.4f+0.2z) + 4-Ver Veto", lambda cf, mv, pw, pe, fo: (0.4*cf+0.4*mv[:,1]+0.2*mv[:,2]) * (1-0.9*pe[:,1])*(1-0.8*pe[:,2])*(1-0.7*fo)),
    ("Decoupled(0.6b+0.25f+0.15z) + 4-Ver Veto", lambda cf, mv, pw, pe, fo: (0.6*cf+0.25*mv[:,1]+0.15*mv[:,2]) * (1-0.9*pe[:,1])*(1-0.8*pe[:,2])*(1-0.7*fo)),
    ("Decoupled(0.5b+0.5f) + 4-Ver Veto", lambda cf, mv, pw, pe, fo: (0.5*cf+0.5*mv[:,1]) * (1-0.9*pe[:,1])*(1-0.8*pe[:,2])*(1-0.7*fo)),
    ("Decoupled(geom b.5*f.3*z.2) + 4-Ver Veto", lambda cf, mv, pw, pe, fo: ((cf+1e-4)**0.5*(mv[:,1]+1e-4)**0.3*(mv[:,2]+1e-4)**0.2) * (1-0.9*pe[:,1])*(1-0.8*pe[:,2])*(1-0.7*fo)),
    ("Decoupled(0.5b+0.3fp+0.2zp) + 4-Ver Veto", lambda cf, mv, pw, pe, fo: (0.5*cf+0.3*mv[:,3]+0.2*mv[:,4]) * (1-0.9*pe[:,1])*(1-0.8*pe[:,2])*(1-0.7*fo)),
]:
    def run_e(sp, st, G_map, ignore_map):
        g = [t.arr(G_map.get(k, [])) for k in st]
        Q = []
        for (bx, cf, mv, pw, pe, fo), gg, k in zip(scored[sp], g, st):
            if len(bx):
                s = fn(cf, mv, pw, pe, fo)
                if ignore_map is not None and len(ignore_map.get(k, [])):
                    d = (far(bx, ignore_map[k]) > 0.1) & (far(bx, gg) < 0.5)
                    bx_u, s_u = bx[~d], s[~d]
                else:
                    bx_u, s_u = bx, s
                o = np.argsort(-s_u)
                Q.append((bx_u[o], s_u[o]))
            else:
                Q.append((bx, cf))
        m95, m50 = b.ap(b.hits(Q, g), Q, g)
        return float(m95), float(m50)
    v95, v50 = run_e("val", val_st, G_ai, A_ai)
    t95, t50 = run_e("test", test_st, G_ai, A_ai)
    h95, h50 = run_e("test", test_st, G_5h, None)
    o95, o50 = run_e("test", test_st, G_orig, None)
    print(f"  {label:44s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)
