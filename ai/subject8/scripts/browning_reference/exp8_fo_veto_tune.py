"""Exp 8: 확인 모델 3개에 이물 검출 결과를 더해, 이물과 겹친 갈변 표시의 점수를 낮춘다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp8_fo_veto_tune.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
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

far = lambda x, b: t.iou(x, t.arr(b)).max(1) if len(b) and len(x) else np.zeros(len(x))

def ioa_max(browning_boxes, fo_boxes, fo_confs):
    """For each browning box, compute max(fo_conf * intersection / browning_area) against real FO detections."""
    if len(browning_boxes) == 0 or len(fo_boxes) == 0:
        return np.zeros(len(browning_boxes), dtype=np.float32)
    b = browning_boxes[:, None, :]  # (N, 1, 4)
    f = fo_boxes[None, :, :]        # (1, M, 4)
    iw = np.maximum(0.0, np.minimum(b[..., 2], f[..., 2]) - np.maximum(b[..., 0], f[..., 0]))
    ih = np.maximum(0.0, np.minimum(b[..., 3], f[..., 3]) - np.maximum(b[..., 1], f[..., 1]))
    inter = iw * ih
    b_area = np.maximum(1.0, (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]))
    ioa = inter / b_area  # (N, M)
    return (ioa * fo_confs[None, :]).max(axis=1).astype(np.float32)

# 1. Run Real Foreign-Object Detector (soup3_v6_cp3_seed42, classes 0,1,2,3,6) on Val & Test (~15 sec!)
print("Running real Foreign-Object Detector (soup3_v6_cp3_seed42) on Val & Test...", flush=True)
fo_yolo = YOLO(str(ROOT / "models/history/kimchi_v6/soup3_v6_cp3_seed42.pt"))
val_st, PV = t.predict("val")
test_st, PT = t.predict("test")

FO_PREDS = {}
for sp, st in [("val", val_st), ("test", test_st)]:
    FO_PREDS[sp] = {}
    for k in st:
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
        r = fo_yolo.predict(im, imgsz=2240, conf=0.15, classes=[0, 1, 2, 3, 6], verbose=False, device=0)[0]
        if len(r.boxes):
            FO_PREDS[sp][k] = (r.boxes.xyxy.cpu().numpy().astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32))
        else:
            FO_PREDS[sp][k] = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
del fo_yolo
torch.cuda.empty_cache()

# 2. Load ALL 3 trained 4-Class ConvNeXt+Lab verifiers (Single-Crop Exp3 + Dual-Crop s42 + Dual-Crop s123)!
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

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
        ft = self.backbone((xt - MEAN) / STD)
        fc = self.backbone((xc - MEAN) / STD)
        return self.head(torch.cat([ft, fc, lab], dim=1))

m_single = ConvNeXtLab4().to(DEVICE)
m_single.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/convnext_lab4_exp3_fp16.pt", map_location=DEVICE))
m_single.eval()

m_duals = []
for sd in (42, 123):
    dm = DualConvNeXtLab4().to(DEVICE)
    dm.load_state_dict(torch.load(ROOT / f"models/history/kimchi_v11/dual_convnext_lab4_s{sd}_fp16.pt", map_location=DEVICE))
    dm.eval()
    m_duals.append(dm)
print("Loaded 3-Verifier Multi-Scale Ensemble (Single + Dual_s42 + Dual_s123)!", flush=True)

def crop_all(im_bgr, box):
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

def score_3verifiers(im_bgr, boxes):
    if len(boxes) == 0: return np.zeros((0, 4), dtype=np.float32)
    ts, cs, ls = [], [], []
    for b in boxes:
        rt, rc, lf = crop_all(im_bgr, b)
        ts.append(rt); cs.append(rc); ls.append(lf)
    probs = []
    for i in range(0, len(ts), 64):
        xt = torch.from_numpy(np.stack(ts[i:i+64]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
        xc = torch.from_numpy(np.stack(cs[i:i+64]).transpose(0,3,1,2)).float().to(DEVICE) / 255.0
        lb = torch.from_numpy(np.stack(ls[i:i+64])).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            ps = 0.5 * (torch.softmax(m_single(xt, lb), 1) + torch.softmax(m_single(torch.flip(xt,[3]), lb), 1))
            pd = 0
            for dm in m_duals:
                pd = pd + 0.5 * (torch.softmax(dm(xt, xc, lb), 1) + torch.softmax(dm(torch.flip(xt,[3]), torch.flip(xc,[3]), lb), 1))
            p = (ps + pd) / 3.0
        probs.append(p.float().cpu().numpy())
    return np.concatenate(probs, axis=0)

RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
RELABEL2 = [f"exp{367+i}_v11_relabel2_from{361+i}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
V10_2 = [k for k in PV if k.startswith(("exp269","exp270","exp271","exp236","exp237","exp238")) and k in PT]
FILL  = [k for k in PV if k.startswith(("exp306","exp307","exp308","exp309","exp310","exp311")) and k in PT]
FAINT = [k for k in PV if k.startswith(("exp349","exp350","exp351","exp352","exp353","exp354")) and k in PT]

ARMS = {
    "relabel1 (6)": RELABEL1,
    "clean+rel1+rel2 (18)": list(t.CLEAN) + RELABEL1 + RELABEL2,
    "ALL_36": V10_2 + FILL + list(t.CLEAN) + FAINT + RELABEL1 + RELABEL2,
}

def photo_auroc(st, Q, G_map):
    y_true = np.array([1 if len(G_map.get(k, [])) > 0 else 0 for k in st])
    y_score = np.array([float(c[0]) if len(c) else 0.0 for _, c in Q])
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))

print("\n=== EXPERIMENT 8: 3-VERIFIER MULTI-SCALE + REAL FO-DETECTOR IoA VETO + VAL-TUNED WEIGHTS ===", flush=True)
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
            p4 = score_3verifiers(im, bx)
            fo_b, fo_c = FO_PREDS[sp][k]
            fo_ioa = ioa_max(bx, fo_b, fo_c)
            items.append((bx, cf, p4, fo_ioa))
        cache[sp] = items

    def run_eval(sp, st, G_map, ignore_map, params):
        a, w_fo, w_not, w_bg, w_det = params
        g = [t.arr(G_map.get(k, [])) for k in st]
        Q = []
        for (bx, cf, p4, fo_ioa), gg, k in zip(cache[sp], g, st):
            if len(bx):
                s = (cf ** (1.0 - a)) * (np.clip(p4[:, 0], 1e-4, 1.0) ** a)
                s = s * (1.0 - w_fo * p4[:, 1]) * (1.0 - w_not * p4[:, 2]) * (1.0 - w_bg * p4[:, 3]) * (1.0 - w_det * fo_ioa)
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

    # Grid search strictly on Val AI!
    base_p = (0.0, 0.0, 0.0, 0.0, 0.0)
    bv95, bv50, _ = run_eval("val", val_st, G_ai, A_ai, base_p)
    best_p, best_v = base_p, bv95
    for a in (0.0, 0.1, 0.2):
        for w_fo in (0.0, 0.5, 0.75, 0.9):
            for w_not in (0.0, 0.5, 0.8):
                for w_bg in (0.0, 0.3, 0.6):
                    for w_det in (0.0, 0.4, 0.7):
                        p = (a, w_fo, w_not, w_bg, w_det)
                        v95, _, _ = run_eval("val", val_st, G_ai, A_ai, p)
                        if v95 > best_v:
                            best_v, best_p = v95, p

    for label, p in [
        ("baseline", base_p),
        ("Val-selected best", best_p),
        ("FO-Det Veto only (w_det=0.7)", (0.0, 0.0, 0.0, 0.0, 0.7)),
    ]:
        v95, v50, _ = run_eval("val", val_st, G_ai, A_ai, p)
        t95, t50, _ = run_eval("test", test_st, G_ai, A_ai, p)
        h95, h50, Q5 = run_eval("test", test_st, G_5h, None, p)
        o95, o50, _ = run_eval("test", test_st, G_orig, None, p)
        auc5 = photo_auroc(test_st, Q5, G_5h)
        print(f"  {label:28s} p={p} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f} | PhotoAUC={auc5:.4f}")
