"""Exp 11: relabel1 6개 · exp374 · 확인 모델 4개를 합쳐 채점한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp11_combine.py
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
from torchvision.ops import nms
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
T = 1408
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

# 1. Tiled inference for exp374 on Val & Test (with horizontal flip TTA too!)
def infer_tiled_tta(weight_path, split):
    model = YOLO(str(weight_path))
    stems = sorted(p.stem for p in (ROOT / f"data/yolo_v10/images/{split}").glob("*.jpg"))
    xs, ys = [0, 1146, 2292, 3440], [0, 1296]
    preds_raw, preds_tta = [], []
    for st in stems:
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{split}/{st}.jpg"))
        tiles = [im[y:y+T, x:x+T] for y in ys for x in xs]
        tiles_f = [cv2.flip(ti, 1) for ti in tiles]
        res0 = model.predict(tiles, imgsz=T, conf=0.005, iou=0.6, classes=[5], verbose=False, device=0)
        res1 = model.predict(tiles_f, imgsz=T, conf=0.005, iou=0.6, classes=[5], verbose=False, device=0)

        def collect(res, flipped=False):
            ab, ac = [], []
            idx = 0
            for y in ys:
                for x in xs:
                    r = res[idx]; idx += 1
                    if len(r.boxes):
                        xyxy = r.boxes.xyxy.cpu().numpy()
                        if flipped:
                            x1_n = T - xyxy[:, 2]; x2_n = T - xyxy[:, 0]
                            xyxy[:, 0], xyxy[:, 2] = x1_n, x2_n
                        xyxy[:, [0, 2]] += x; xyxy[:, [1, 3]] += y
                        ab.append(xyxy); ac.append(r.boxes.conf.cpu().numpy())
            if ab:
                bx = np.concatenate(ab, 0); cf = np.concatenate(ac, 0)
                keep = nms(torch.from_numpy(bx).float(), torch.from_numpy(cf).float(), 0.6).numpy()
                bx, cf = bx[keep], cf[keep]
                o = np.argsort(-cf)
                return (bx[o], cf[o])
            return (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))

        p0 = collect(res0, False)
        p1 = collect(res1, True)
        preds_raw.append(p0)
        preds_tta.append(p1)
    return stems, preds_raw, preds_tta

exp374_pt = ROOT / "models/history/kimchi_v11/exp374_v11_noerase_from361_seed42.pt"
print("Running exp374 tiled + flip-TTA on Val & Test...", flush=True)
val_st, p374_v0, p374_v1 = infer_tiled_tta(exp374_pt, "val")
test_st, p374_t0, p374_t1 = infer_tiled_tta(exp374_pt, "test")

# 2. Real FO Detector (soup3_v6_cp3_seed42)
fo_yolo = YOLO(str(ROOT / "models/history/kimchi_v6/soup3_v6_cp3_seed42.pt"))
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

# 3. Load 4-Verifier (Swin-T ViT + ConvNeXt Single + Dual s42 + Dual s123)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1,3,1,1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1,3,1,1)

class DualSwinLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.swin_t(weights=None)
        self.backbone.head = nn.Identity()
        self.head = nn.Sequential(nn.Linear(768*2+12, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 4))
    def forward(self, xt, xc, lab):
        return self.head(torch.cat([self.backbone((xt-MEAN)/STD), self.backbone((xc-MEAN)/STD), lab], 1))

class ConvNeXtLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=None)
        self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        self.head = nn.Sequential(nn.Linear(768+12, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 4))
    def forward(self, x, lab):
        return self.head(torch.cat([self.backbone((x-MEAN)/STD), lab], 1))

class DualConvNeXtLab4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = M.convnext_tiny(weights=None)
        self.backbone.classifier = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        self.head = nn.Sequential(nn.Linear(768*2+12, 256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 4))
    def forward(self, xt, xc, lab):
        return self.head(torch.cat([self.backbone((xt-MEAN)/STD), self.backbone((xc-MEAN)/STD), lab], 1))

swin = DualSwinLab4().to(DEVICE)
swin.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/dual_swint_lab4_exp10_fp16.pt", map_location=DEVICE))
swin.eval()
m_single = ConvNeXtLab4().to(DEVICE)
m_single.load_state_dict(torch.load(ROOT / "models/history/kimchi_v11/convnext_lab4_exp3_fp16.pt", map_location=DEVICE))
m_single.eval()
m_duals = []
for sd in (42, 123):
    dm = DualConvNeXtLab4().to(DEVICE)
    dm.load_state_dict(torch.load(ROOT / f"models/history/kimchi_v11/dual_convnext_lab4_s{sd}_fp16.pt", map_location=DEVICE))
    dm.eval(); m_duals.append(dm)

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
    in_m = in_lab.mean(axis=(0, 1))
    rg_m = np.median(cc_lab.reshape(-1, 3), axis=0)
    d = in_m - rg_m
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

_, PV = t.predict("val")
_, PT = t.predict("test")
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]

ARMS = {
    "relabel1(6) + exp374 (7개)": ([PV[m] for m in RELABEL1] + [p374_v0], [PT[m] for m in RELABEL1] + [p374_t0]),
    "relabel1(6) + exp374(TTA) (8개)": ([PV[m] for m in RELABEL1] + [p374_v0, p374_v1], [PT[m] for m in RELABEL1] + [p374_t0, p374_t1]),
}

print("\n=== EXPERIMENT 11: relabel1 + exp374 + SWIN-T(ViT) & CNN+ViT 4-VERIFIER + FO-DET VETO ===", flush=True)
for arm_name, (pv_list, pt_list) in ARMS.items():
    print(f"\n--- {arm_name} ---", flush=True)
    cache = {}
    for sp, st, plist in [("val", val_st, pv_list), ("test", test_st, pt_list)]:
        fused = t.b.fuse(plist, 0.7)
        items = []
        for k, (bx, cf) in zip(st, fused):
            keep = cf >= 0.005
            bx, cf = bx[keep], cf[keep]
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
            pw, pe = score_all_verifiers(im, bx)
            fo_ioa = ioa_max(bx, *FO_PREDS[sp][k])
            items.append((bx, cf, pw, pe, fo_ioa))
        cache[sp] = items

    for label, mode, w_fo, w_not, w_det in [
        ("baseline (no veto)", "none", 0.0, 0.0, 0.0),
        ("Swin-T ViT + FO-Det Veto", "swin", 0.9, 0.8, 0.7),
        ("CNN+ViT 4-Verifier + FO-Det Veto", "ens", 0.9, 0.8, 0.7),
        ("CNN+ViT 4-Verifier (strong veto)", "ens", 0.95, 0.9, 0.8),
    ]:
        def run_e(sp, st, G_map, ignore_map):
            g = [t.arr(G_map.get(k, [])) for k in st]
            Q = []
            for (bx, cf, pw, pe, fo_ioa), gg, k in zip(cache[sp], g, st):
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
            m95, m50 = t.b.ap(t.b.hits(Q, g), Q, g)
            return float(m95), float(m50)
        v95, v50 = run_e("val", val_st, G_ai, A_ai)
        t95, t50 = run_e("test", test_st, G_ai, A_ai)
        h95, h50 = run_e("test", test_st, G_5h, None)
        o95, o50 = run_e("test", test_st, G_orig, None)
        print(f"  {label:36s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}")
