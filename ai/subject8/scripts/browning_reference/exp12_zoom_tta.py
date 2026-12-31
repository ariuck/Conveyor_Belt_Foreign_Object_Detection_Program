"""Exp 12: 확대 · 뒤집기 비교. 뒤 실험이 함께 쓰는 이물 예측 fo_preds_cache.pkl 도 여기서 만든다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp12_zoom_tta.py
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
from torchvision.ops import nms
from ultralytics import YOLO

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
DEVICE = "cuda"
T = 1408
W_IMG, H_IMG = 4848, 2704

RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
MODEL_PATHS = {m: ROOT / "models/history/kimchi_v11" / f"{m}.pt" for m in RELABEL1}
MODEL_PATHS["exp374_v11_noerase_from361_seed42"] = ROOT / "models/history/kimchi_v11/exp374_v11_noerase_from361_seed42.pt"

# Standard 1408 tiles (8 tiles)
STD_XS, STD_YS = [0, 1146, 2292, 3440], [0, 1296]
# Zoomed 1024->1408 tiles (18 tiles, 1.375x magnification, shifted tile seams!)
ZOOM_CROP = 1024
ZOOM_XS = [0, 765, 1530, 2295, 3060, 3824]
ZOOM_YS = [0, 840, 1680]

def flip_img(im, mode):
    if mode == "h": return cv2.flip(im, 1)
    if mode == "v": return cv2.flip(im, 0)
    if mode == "hv": return cv2.flip(im, -1)
    return im

def unflip_xyxy(xyxy, mode, size):
    out = xyxy.copy()
    if mode in ("h", "hv"):
        out[:, 0], out[:, 2] = size - xyxy[:, 2], size - xyxy[:, 0]
    if mode in ("v", "hv"):
        out[:, 1], out[:, 3] = size - xyxy[:, 3], size - xyxy[:, 1]
    return out

def infer_grid(model, im, xs, ys, crop_sz, flip_mode):
    tiles = []
    for y in ys:
        for x in xs:
            patch = im[y:y+crop_sz, x:x+crop_sz]
            if crop_sz != T:
                patch = cv2.resize(patch, (T, T), interpolation=cv2.INTER_LINEAR)
            if flip_mode != "orig":
                patch = flip_img(patch, flip_mode)
            tiles.append(patch)
    # Run in chunks of 9 to keep VRAM comfortable
    ab, ac = [], []
    scale = crop_sz / float(T)
    idx = 0
    coords = [(x, y) for y in ys for x in xs]
    for start in range(0, len(tiles), 9):
        chunk = tiles[start:start+9]
        res = model.predict(chunk, imgsz=T, conf=0.005, iou=0.6, classes=[5], half=True, verbose=False, device=0)
        for r in res:
            x, y = coords[idx]; idx += 1
            if len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                if flip_mode != "orig":
                    xyxy = unflip_xyxy(xyxy, flip_mode, T)
                if scale != 1.0:
                    xyxy *= scale
                xyxy[:, [0, 2]] += x
                xyxy[:, [1, 3]] += y
                ab.append(xyxy)
                ac.append(r.boxes.conf.cpu().numpy().astype(np.float32))
    if ab:
        bx = np.concatenate(ab, 0)
        cf = np.concatenate(ac, 0)
        keep = nms(torch.from_numpy(bx).float(), torch.from_numpy(cf).float(), 0.6).numpy()
        bx, cf = bx[keep], cf[keep]
        o = np.argsort(-cf)
        return (bx[o], cf[o])
    return (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))

cache_path = CACHE / "exp12_zoom_tta_cache.pkl"
val_st = sorted(p.stem for p in (ROOT / "data/yolo_v10/images/val").glob("*.jpg"))
test_st = sorted(p.stem for p in (ROOT / "data/yolo_v10/images/test").glob("*.jpg"))

if cache_path.exists():
    C = pickle.load(open(cache_path, "rb"))
    print("Loaded cached exp12 predictions:", list(C["val"].keys()), flush=True)
else:
    C = {"val_st": val_st, "test_st": test_st, "val": {}, "test": {}}

# Preload images into RAM? 185 * 4848 * 2704 * 3 ~ 7.2GB, let's read per split per model or cache split images (104 imgs ~ 4GB) -> fast!
for sp, stems in [("val", val_st), ("test", test_st)]:
    needed = [m for m in MODEL_PATHS if m not in C[sp]]
    if not needed:
        continue
    print(f"Loading {len(stems)} {sp} images into RAM...", flush=True)
    imgs = [cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{st}.jpg")) for st in stems]
    for m_name in needed:
        t0 = time.time()
        model = YOLO(str(MODEL_PATHS[m_name]))
        views = {k: [] for k in ("std_orig", "std_h", "std_v", "std_hv", "zoom_orig", "zoom_h")}
        for im in imgs:
            views["std_orig"].append(infer_grid(model, im, STD_XS, STD_YS, T, "orig"))
            views["std_h"].append(infer_grid(model, im, STD_XS, STD_YS, T, "h"))
            views["std_v"].append(infer_grid(model, im, STD_XS, STD_YS, T, "v"))
            views["std_hv"].append(infer_grid(model, im, STD_XS, STD_YS, T, "hv"))
            views["zoom_orig"].append(infer_grid(model, im, ZOOM_XS, ZOOM_YS, ZOOM_CROP, "orig"))
            views["zoom_h"].append(infer_grid(model, im, ZOOM_XS, ZOOM_YS, ZOOM_CROP, "h"))
        C[sp][m_name] = views
        del model; torch.cuda.empty_cache()
        pickle.dump(C, open(cache_path, "wb"))
        print(f"  [{sp}] {m_name} done in {time.time()-t0:.1f}s", flush=True)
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

far = lambda x, b: t.iou(x, t.arr(b)).max(1) if len(b) and len(x) else np.zeros(len(x))

def eval_preds(st, preds, G_map, ignore_map=None):
    g = [t.arr(G_map.get(k, [])) for k in st]
    Q = []
    for (x, c), gg, k in zip(preds, g, st):
        if ignore_map is not None and len(x) and len(ignore_map.get(k, [])):
            d = (far(x, ignore_map[k]) > 0.1) & (far(x, gg) < 0.5)
            Q.append((x[~d], c[~d]))
        else:
            Q.append((x, c))
    m95, m50 = t.b.ap(t.b.hits(Q, g), Q, g)
    return float(m95), float(m50)

# Weighted WBF helper (allows giving different weights to std vs zoom views)
def weighted_fuse(sources, weights=None, iou=0.70, max_det=300):
    if weights is None:
        weights = [1.0] * len(sources)
    w_sum = float(sum(weights))
    out = []
    for per in zip(*sources):
        ab, ac, aw = [], [], []
        for (bx, cf), w in zip(per, weights):
            if len(bx):
                ab.append(bx.astype(np.float64))
                ac.append(cf.astype(np.float64))
                aw.append(np.full(len(cf), w, dtype=np.float64))
        if not ab:
            out.append((np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
            continue
        boxes = np.concatenate(ab, 0)
        confs = np.concatenate(ac, 0)
        wts = np.concatenate(aw, 0)
        order = np.argsort(-(confs * wts))
        boxes, confs, wts = boxes[order], confs[order], wts[order]
        # Fast greedy WBF
        cl_boxes = []   # weighted sum of boxes
        cl_wsum = []    # sum of conf * w
        cl_score = []   # sum of conf * w (capped per source? here each view is 1 source)
        cl_rep = []     # current mean box
        for b, c, w in zip(boxes, confs, wts):
            if cl_rep:
                reps = np.array(cl_rep)
                iw = np.clip(np.minimum(reps[:, 2], b[2]) - np.maximum(reps[:, 0], b[0]), 0, None)
                ih = np.clip(np.minimum(reps[:, 3], b[3]) - np.maximum(reps[:, 1], b[1]), 0, None)
                inter = iw * ih
                area = (reps[:, 2] - reps[:, 0]) * (reps[:, 3] - reps[:, 1])
                ious = inter / (area + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
                j = int(np.argmax(ious))
                if ious[j] >= iou:
                    cw = c * w
                    cl_boxes[j] += b * cw
                    cl_wsum[j] += cw
                    cl_score[j] += cw
                    cl_rep[j] = cl_boxes[j] / cl_wsum[j]
                    continue
            cw = c * w
            cl_boxes.append(b * cw)
            cl_wsum.append(cw)
            cl_score.append(cw)
            cl_rep.append(b.copy())
        fb = np.array(cl_rep, dtype=np.float32)
        fc = np.array(cl_score, dtype=np.float32) / w_sum
        o = np.argsort(-fc)[:max_det]
        out.append((fb[o], fc[o]))
    return out

ALL7 = list(MODEL_PATHS.keys())
print("\n=== EXPERIMENT 12 PART A: RAW MULTI-SCALE + 4-WAY TTA FUSION (NO VERIFIER YET) ===", flush=True)
configs = [
    ("Base: 7 models std_orig (7 views)", ["std_orig"], [1.0], 0.70),
    ("4-Way Flip TTA (28 views, iou=0.70)", ["std_orig", "std_h", "std_v", "std_hv"], [1.0, 1.0, 1.0, 1.0], 0.70),
    ("Zoom 1.375x ONLY (14 views, iou=0.70)", ["zoom_orig", "zoom_h"], [1.0, 1.0], 0.70),
    ("Std + Zoom orig (14 views, iou=0.70)", ["std_orig", "zoom_orig"], [1.0, 1.0], 0.70),
    ("4-Way Std + 2-Way Zoom (42 views, w=1:1, iou=0.70)", ["std_orig", "std_h", "std_v", "std_hv", "zoom_orig", "zoom_h"], [1,1,1,1,1,1], 0.70),
    ("4-Way Std + 2-Way Zoom (42 views, w=1:1.5, iou=0.70)", ["std_orig", "std_h", "std_v", "std_hv", "zoom_orig", "zoom_h"], [1,1,1,1,1.5,1.5], 0.70),
    ("4-Way Std + 2-Way Zoom (42 views, w=1:0.7, iou=0.70)", ["std_orig", "std_h", "std_v", "std_hv", "zoom_orig", "zoom_h"], [1,1,1,1,0.7,0.7], 0.70),
    ("4-Way Std + 2-Way Zoom (42 views, w=1:1, iou=0.65)", ["std_orig", "std_h", "std_v", "std_hv", "zoom_orig", "zoom_h"], [1,1,1,1,1,1], 0.65),
    ("4-Way Std + 2-Way Zoom (42 views, w=1:1, iou=0.75)", ["std_orig", "std_h", "std_v", "std_hv", "zoom_orig", "zoom_h"], [1,1,1,1,1,1], 0.75),
]

best_val = -1.0
best_cfg = None
best_fused = {}

for name, vkeys, vwts, iou_t in configs:
    pv_src = [C["val"][m][vk] for m in ALL7 for vk in vkeys]
    pt_src = [C["test"][m][vk] for m in ALL7 for vk in vkeys]
    wts = [w for _ in ALL7 for w in vwts]
    fv = weighted_fuse(pv_src, wts, iou=iou_t)
    ft = weighted_fuse(pt_src, wts, iou=iou_t)
    v95, v50 = eval_preds(val_st, fv, G_ai, A_ai)
    t95, t50 = eval_preds(test_st, ft, G_ai, A_ai)
    h95, h50 = eval_preds(test_st, ft, G_5h, None)
    o95, o50 = eval_preds(test_st, ft, G_orig, None)
    print(f"  {name:52s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)
    if v95 > best_val:
        best_val = v95
        best_cfg = name
        best_fused = {"val": fv, "test": ft}

print(f"\n>>> Best Raw Config (strictly by Val AI): {best_cfg} (Val AI={best_val:.4f})", flush=True)

# Now apply our Swin-T + ConvNeXt 4-Verifier + FO-Det Soft-Veto on Best Raw Config!
print("\n=== EXPERIMENT 12 PART B: BEST MULTI-SCALE TTA + SWIN-T & 4-VERIFIER + FO-DET VETO ===", flush=True)
fo_cache_path = CACHE / "fo_preds_cache.pkl"
if fo_cache_path.exists():
    FO_PREDS = pickle.load(open(fo_cache_path, "rb"))
else:
    fo_yolo = YOLO(str(ROOT / "models/history/kimchi_v6/soup3_v6_cp3_seed42.pt"))
    FO_PREDS = {}
    for sp, st in [("val", val_st), ("test", test_st)]:
        FO_PREDS[sp] = {}
        for k in st:
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
            r = fo_yolo.predict(im, imgsz=2240, conf=0.15, classes=[0, 1, 2, 3, 6], verbose=False, device=0)[0]
            FO_PREDS[sp][k] = (r.boxes.xyxy.cpu().numpy().astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32)) if len(r.boxes) else (np.zeros((0,4),np.float32), np.zeros(0,np.float32))
    del fo_yolo; torch.cuda.empty_cache()
    pickle.dump(FO_PREDS, open(fo_cache_path, "wb"))

def ioa_max(bb, fb, fc):
    if len(bb) == 0 or len(fb) == 0: return np.zeros(len(bb), dtype=np.float32)
    b, f = bb[:, None, :], fb[None, :, :]
    inter = np.maximum(0.0, np.minimum(b[...,2], f[...,2]) - np.maximum(b[...,0], f[...,0])) * np.maximum(0.0, np.minimum(b[...,3], f[...,3]) - np.maximum(b[...,1], f[...,1]))
    return (inter / np.maximum(1.0, (b[...,2]-b[...,0])*(b[...,3]-b[...,1])) * fc[None, :]).max(1).astype(np.float32)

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

scored = {}
for sp, st in [("val", val_st), ("test", test_st)]:
    items = []
    for k, (bx, cf) in zip(st, best_fused[sp]):
        keep = cf >= 0.005
        bx, cf = bx[keep], cf[keep]
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{k}.jpg"))
        pw, pe = score_all_verifiers(im, bx)
        fo_ioa = ioa_max(bx, *FO_PREDS[sp][k])
        items.append((bx, cf, pw, pe, fo_ioa))
    scored[sp] = items

for label, mode, w_fo, w_not, w_det, boost_p0 in [
    ("raw (no veto)", "none", 0.0, 0.0, 0.0, 0.0),
    ("Swin-T ViT + FO-Det Veto", "swin", 0.9, 0.8, 0.7, 0.0),
    ("CNN+ViT 4-Verifier + FO-Det Veto", "ens", 0.9, 0.8, 0.7, 0.0),
    ("CNN+ViT 4-Ver + Veto + P_brown^0.15 boost", "ens", 0.9, 0.8, 0.7, 0.15),
    ("CNN+ViT 4-Ver + Veto + P_brown^0.30 boost", "ens", 0.9, 0.8, 0.7, 0.30),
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
                    if boost_p0 > 0:
                        s = s * (np.clip(p4[:, 0], 1e-4, 1.0) ** boost_p0)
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
    print(f"  {label:44s} | ValAI={v95:.4f}/{v50:.4f} | TestAI={t95:.4f}/{t50:.4f} | Test5H={h95:.4f}/{h50:.4f} | TestOrig={o95:.4f}/{o50:.4f}", flush=True)
