"""Exp 12: 7개 모델을 FP32 로 뒤집기 · 확대 6가지로 예측해 exp12_fp32_cache.pkl 에 저장하고 채점한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp12_fp32_multiview.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import pickle
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as M
from ultralytics.nn.tasks import load_checkpoint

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

RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
MODEL_PATHS = {m: ROOT / "models/history/kimchi_v11" / f"{m}.pt" for m in RELABEL1}
MODEL_PATHS["exp374_v11_noerase_from361_seed42"] = ROOT / "models/history/kimchi_v11/exp374_v11_noerase_from361_seed42.pt"
ALL7 = list(MODEL_PATHS.keys())

val_st = sorted(p.stem for p in (ROOT / "data/yolo_v10/images/val").glob("*.jpg"))
test_st = sorted(p.stem for p in (ROOT / "data/yolo_v10/images/test").glob("*.jpg"))

cache_path = CACHE / "exp12_fp32_cache.pkl"
C = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {"val_st": val_st, "test_st": test_st, "val": {}, "test": {}}

for sp, stems in [("val", val_st), ("test", test_st)]:
    needed = [m for m in ALL7 if m not in C[sp]]
    if not needed:
        continue
    print(f"Loading {len(stems)} {sp} images into RAM...", flush=True)
    imgs = [cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{st}.jpg")) for st in stems]
    for m_name in needed:
        t0 = time.time()
        net = load_checkpoint(str(MODEL_PATHS[m_name]), device="cpu")[0].float().fuse(verbose=False).eval().cuda()
        views = {k: [] for k in ("t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h")}
        for im in imgs:
            r1 = b.look(net, im, "t1408", ("none", "h", "v", "hv"))
            for fl in ("none", "h", "v", "hv"):
                views[f"t1408_{fl}"].append(r1[fl])
            r2 = b.look(net, im, "t1120u", ("none", "h"))
            for fl in ("none", "h"):
                views[f"t1120u_{fl}"].append(r2[fl])
        C[sp][m_name] = views
        del net; torch.cuda.empty_cache()
        pickle.dump(C, open(cache_path, "wb"))
        print(f"  [{sp}] {m_name} FP32 6-view done in {time.time()-t0:.1f}s", flush=True)
    del imgs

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

print("\n=== EXPERIMENT 12 (EXACT FP32): MULTI-VIEW + BICUBIC ZOOM WBF (RAW) ===", flush=True)
configs = [
    ("Base: 7 models t1408_none (7 views)", ["t1408_none"], 0.70),
    ("t1408 2-way (none+h, 14 views, iou=0.70)", ["t1408_none", "t1408_h"], 0.70),
    ("t1408 4-way TTA (28 views, iou=0.70)", ["t1408_none", "t1408_h", "t1408_v", "t1408_hv"], 0.70),
    ("t1120u 1.26x Zoom ONLY (14 views, iou=0.70)", ["t1120u_none", "t1120u_h"], 0.70),
    ("t1408_none + t1120u_none (14 views, iou=0.70)", ["t1408_none", "t1120u_none"], 0.70),
    ("t1408 4-way + t1120u 2-way (42 views, iou=0.70)", ["t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h"], 0.70),
    ("t1408 4-way + t1120u 2-way (42 views, iou=0.65)", ["t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h"], 0.65),
    ("t1408 4-way + t1120u 2-way (42 views, iou=0.75)", ["t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h"], 0.75),
    ("t1408 4-way (28 views, iou=0.65)", ["t1408_none", "t1408_h", "t1408_v", "t1408_hv"], 0.65),
]

best_val = -1.0
best_cfg = None
fused_by_cfg = {}

for name, vkeys, iou_t in configs:
    pv_src = [C["val"][m][vk] for m in ALL7 for vk in vkeys]
    pt_src = [C["test"][m][vk] for m in ALL7 for vk in vkeys]
    fv = b.fuse(pv_src, iou_t)
    ft = b.fuse(pt_src, iou_t)
    v95, v50 = eval_preds(val_st, fv, G_ai, A_ai)
    t95, t50 = eval_preds(test_st, ft, G_ai, A_ai)
    h95, h50 = eval_preds(test_st, ft, G_5h, None)
    o95, o50 = eval_preds(test_st, ft, G_orig, None)
    print(f"  {name:50s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)
    fused_by_cfg[name] = {"val": fv, "test": ft}
    if v95 > best_val:
        best_val = v95
        best_cfg = name

print(f"\n>>> Best Raw Config (strictly by Val AI): {best_cfg} (Val AI={best_val:.4f})", flush=True)

# Evaluate TOP 2 configs (best_cfg + 4-way t1408) with Verifiers + FO-Det Soft-Veto!
FO_PREDS = pickle.load(open(CACHE / "fo_preds_cache.pkl", "rb"))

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

check_cfgs = list(dict.fromkeys([best_cfg, "t1408 4-way TTA (28 views, iou=0.70)", "t1408 4-way + t1120u 2-way (42 views, iou=0.70)"]))
for cfg_name in check_cfgs:
    print(f"\n=== EXP 12 VERIFIER EVALUATION: {cfg_name} ===", flush=True)
    scored = {}
    for sp, st in [("val", val_st), ("test", test_st)]:
        items = []
        for k, (bx, cf) in zip(st, fused_by_cfg[cfg_name][sp]):
            keep = cf >= 0.003
            bx, cf = bx[keep], cf[keep]
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
            pw, pe = score_all_verifiers(im, bx)
            fo_ioa = ioa_max(bx, *FO_PREDS[sp][k])
            items.append((bx, cf, pw, pe, fo_ioa))
        scored[sp] = items
    for label, mode, w_fo, w_not, w_det in [
        ("raw (no veto)", "none", 0.0, 0.0, 0.0),
        ("Swin-T ViT + FO-Det Veto", "swin", 0.9, 0.8, 0.7),
        ("CNN+ViT 4-Verifier + FO-Det Veto", "ens", 0.9, 0.8, 0.7),
        ("CNN+ViT 4-Verifier (strong veto 0.95/0.9/0.8)", "ens", 0.95, 0.9, 0.8),
    ]:
        def run_e(sp, st, G_map, ignore_map):
            g = [t.arr(G_map.get(k, [])) for k in st]
            Q = []
            for (bx, cf, pw, pe, fo_ioa), gg, k in zip(scored[sp], g, st):
                if len(bx):
                    if mode == "none":
                        s = cf
                    else:
                        p4 = pe if mode == "ens" else pw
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
            m95, m50 = b.ap(b.hits(Q, g), Q, g)
            return float(m95), float(m50)
        v95, v50 = run_e("val", val_st, G_ai, A_ai)
        t95, t50 = run_e("test", test_st, G_ai, A_ai)
        h95, h50 = run_e("test", test_st, G_5h, None)
        o95, o50 = run_e("test", test_st, G_orig, None)
        print(f"  {label:46s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)
