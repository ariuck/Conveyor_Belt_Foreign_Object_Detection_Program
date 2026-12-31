"""Exp 16: 검수 기준 갈변 라벨(manifests/kimchi_v11/browning_reviewed.csv)로 갈변 조합을 다시 비교한다. GPU 필요.

쓰는 법: .venv/bin/python scripts/browning_reference/exp16_reviewed_labels.py    → 화면 출력 (저장한 결과: reports/06_browning/exp16_reviewed_labels.txt)
학습은 하지 않는다. Exp 12 · 13 의 예측 파일이 있어야 한다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
Val 최고 조합이 사진을 1,000번 다시 뽑아 90% 이상에서 높지 않아(89.5%) 최종 모델을 바꾸지 않았다. 모두 참고 점수다.
"""
import csv
import importlib.util
import os
import pickle
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as M

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/yolo_v10_cache/browning_reference"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

def load_mod(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

m101 = load_mod("m101", "101_score_faint_v11.py")
b = m101.b
DEVICE = "cuda"

# Load official browning_reviewed.csv (EXACT same GT as scripts/109_reviewed_labels_v11.py)
rev_rows = list(csv.DictReader(open(ROOT / "manifests/kimchi_v11/browning_reviewed.csv", encoding="utf-8-sig")))
val_st, PV_all = m101.predict("val")
test_st, PT_all = m101.predict("test")
G_rev = {
    "val": [m101.arr([m101.xy(r) for r in rev_rows if r["split"] == "val" and r["stem"] == k]) for k in val_st],
    "test": [m101.arr([m101.xy(r) for r in rev_rows if r["split"] == "test" and r["stem"] == k]) for k in test_st],
}
print(f"Loaded browning_reviewed.csv: Val={sum(map(len, G_rev['val']))} boxes ({len(val_st)} imgs), Test={sum(map(len, G_rev['test']))} boxes ({len(test_st)} imgs)", flush=True)

# Load FP32 6-view caches from Exp 12 & Exp 13 (exp361..366 + exp374..377)
C12 = pickle.load(open(CACHE / "exp12_fp32_cache.pkl", "rb"))
C13 = pickle.load(open(CACHE / "exp13_fp32_cache.pkl", "rb"))
C = {"val": {**C12["val"], **C13["val"]}, "test": {**C12["test"], **C13["test"]}}
FO_PREDS = pickle.load(open(CACHE / "fo_preds_cache.pkl", "rb"))

# Families
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(m101.CLEAN)]
RELABEL2 = [f"exp{367+i}_v11_relabel2_from{361+i}_{n.split('_')[-1]}" for i, n in enumerate(m101.CLEAN)]
CLEAN6 = list(m101.CLEAN)
FAINT6 = list(m101.FAINT)
V11_6 = [f"exp{355+i}_v11_from{349+i}_{n.split('_')[-1]}" for i, n in enumerate(m101.CLEAN)]
NEW4 = [
    "exp374_v11_noerase_from361_seed42",
    "exp375_v11_noerase_from362_seed123",
    "exp376_v11_noerase_from363_seed7",
    "exp377_v11_boxprec_from364_seed42",
]
ALL10_FP32 = RELABEL1 + NEW4
COMMON_OLD = [m for m in PV_all if m in PT_all]

def get_pred(sp, m):
    if m in C[sp]: return C[sp][m]["t1408_none"]
    return (PV_all if sp == "val" else PT_all)[m]

# Exact evaluation matching 109_reviewed_labels_v11.py
def eval_reviewed(sp, preds, thr=None, boot=0):
    G = G_rev[sp]
    H = b.hits(preds, G)
    m95, m50 = b.ap(H, preds, G)
    total_gt = sum(map(len, G))
    if thr is None:
        # Pick Val F1 optimal threshold in [0.10, 0.125, ..., 0.50]
        best_f1, best_t = -1.0, 0.20
        for t_try in np.arange(0.10, 0.501, 0.025):
            tp = sum(int(h[c >= t_try, 0].sum()) for h, (_, c) in zip(H, preds))
            n_p = sum(int((c >= t_try).sum()) for _, c in preds)
            f1 = 2 * tp / max(1, n_p + total_gt)
            if f1 > best_f1:
                best_f1, best_t = f1, round(float(t_try), 3)
        thr = best_t
    tp = sum(int(h[c >= thr, 0].sum()) for h, (_, c) in zip(H, preds))
    n_p = sum(int((c >= thr).sum()) for _, c in preds)
    fp = n_p - tp
    f1 = 2 * tp / max(1, n_p + total_gt)
    S = None
    if boot > 0:
        rng = np.random.default_rng(0)
        S = np.array([b.ap(H, preds, G, idx=rng.integers(0, len(G), len(G)))[0] for _ in range(boot)])
    return dict(m95=float(m95), m50=float(m50), tp=tp, gt=total_gt, fp=fp, f1=f1, thr=thr), S

# 1. Benchmark detector families (RAW, before verifier)
FAMILIES = [
    ("BASE: ens_v11_2 (relabel1 6개)", RELABEL1),
    ("relabel1 + exp374 (7개)", RELABEL1 + NEW4[:1]),
    ("relabel1 + exp374 + exp376 (8개)", RELABEL1 + [NEW4[0], NEW4[2]]),
    ("relabel1 + exp374..376 (9개)", RELABEL1 + NEW4[:3]),
    ("relabel1 + exp374..377 (10개)", ALL10_FP32),
    ("relabel1(6) + faint(6) (12개)", RELABEL1 + FAINT6),
    ("relabel1(6) + v11_355~360(6) (12개)", RELABEL1 + V11_6),
    ("relabel1(6) + clean(6) (12개)", RELABEL1 + CLEAN6),
    ("relabel1(6) + relabel2(6) (12개)", RELABEL1 + RELABEL2),
    ("relabel1(6) + faint(6) + NEW4(4) (16개)", RELABEL1 + FAINT6 + NEW4),
    ("relabel1(6) + v11(6) + NEW4(4) (16개)", RELABEL1 + V11_6 + NEW4),
    ("relabel1(6) + clean(6) + faint(6) (18개)", RELABEL1 + CLEAN6 + FAINT6),
    ("relabel1(6) + clean(6) + faint(6) + NEW4(4) (22개)", RELABEL1 + CLEAN6 + FAINT6 + NEW4),
    ("relabel1(2x) + faint(1x) + NEW4(1x) (22 slots)", RELABEL1 + RELABEL1 + FAINT6 + NEW4),
    ("relabel1(2x) + v11(1x) + NEW4(1x) (22 slots)", RELABEL1 + RELABEL1 + V11_6 + NEW4),
    ("ALL_40 (기존 36개 + NEW4)", COMMON_OLD + NEW4),
]

print("\n=== EXP 16 PART 1: RAW DETECTOR FAMILIES ON OFFICIAL browning_reviewed.csv (Val 1216 / Test 1027) ===", flush=True)
fused_cache = {}
best_raw_name, best_raw_v = None, -1.0
for name, mlist in FAMILIES:
    fv = b.fuse([get_pred("val", m) for m in mlist], 0.70)
    ft = b.fuse([get_pred("test", m) for m in mlist], 0.70)
    rv, _ = eval_reviewed("val", fv, thr=None)
    rt, _ = eval_reviewed("test", ft, thr=rv["thr"])
    fused_cache[name] = (fv, ft, rv["thr"], mlist)
    print(f"  {name:50s} | Val={rv['m95']:.4f}/{rv['m50']:.4f} ({rv['tp']}/{rv['gt']} FP={rv['fp']:3d} F1={rv['f1']:.3f} @{rv['thr']:.3f}) | Test={rt['m95']:.4f}/{rt['m50']:.4f} ({rt['tp']}/{rt['gt']} FP={rt['fp']:3d} F1={rt['f1']:.3f})", flush=True)
    if rv["m95"] > best_raw_v:
        best_raw_v = rv["m95"]; best_raw_name = name

print(f"\n>>> Best Raw Family on Val (reviewed): {best_raw_name} (Val={best_raw_v:.4f})", flush=True)

# 2. Apply Triple-Arch 5-Verifier + Real FO-Detector IoA Soft-Veto + 60-View Decoupled Agreement + Soft-NMS!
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

def compute_60view_ag(sp, base_preds):
    out = []
    for idx, (bx, cf) in enumerate(base_preds):
        n = len(bx)
        if n == 0: out.append(np.zeros(0, np.float32)); continue
        cnt = np.zeros(n, np.float32)
        for m in ALL10_FP32:
            for vk in ("t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h"):
                vb, vc = C[sp][m][vk][idx]
                if len(vb) == 0: continue
                im = m101.iou(bx, vb)
                mc = np.where(im >= 0.50, vc[None, :], 0.0).max(axis=1)
                cnt += (mc >= 0.05).astype(np.float32)
        out.append(cnt / 60.0)
    return out

def soft_nms_decay(bx, sc, iou_thr=0.55, decay=0.35):
    if len(bx) <= 1: return bx, sc
    o = np.argsort(-sc)
    bx, sc = bx[o].copy(), sc[o].copy()
    for i in range(len(bx)):
        if i + 1 >= len(bx): break
        u = m101.iou(bx[i:i+1], bx[i+1:])[0]
        dup = u >= iou_thr
        if dup.any(): sc[i+1:][dup] *= decay
    o2 = np.argsort(-sc)
    return bx[o2], sc[o2]

# Evaluate top 4 families + BASE with 5-Verifier + FO-Det Veto + 60-View Agreement + Soft-NMS!
top_fams = sorted(fused_cache.keys(), key=lambda k: eval_reviewed("val", fused_cache[k][0])[0]["m95"], reverse=True)[:4]
check_fams = list(dict.fromkeys(["BASE: ens_v11_2 (relabel1 6개)", "relabel1 + exp374 (7개)"] + top_fams))

_, base_S = eval_reviewed("val", fused_cache["BASE: ens_v11_2 (relabel1 6개)"][0], boot=1000)

best_overall = None
for fname in check_fams:
    fv, ft, _, _ = fused_cache[fname]
    print(f"\n=== EXP 16 PART 2: 3-ARCH 5-VERIFIER + FO-DET VETO + 60-VIEW ON [{fname}] ===", flush=True)
    ag_v = compute_60view_ag("val", fv)
    ag_t = compute_60view_ag("test", ft)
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

    for rname, alpha, use_snms, use_veto in [
        ("Raw", 0.0, False, False),
        ("5-Ver + FO-Det Veto", 0.0, False, True),
        ("5-Ver + FO-Det + 60-View(0.50)", 0.50, False, True),
        ("5-Ver + FO-Det + 60-View(0.75)", 0.75, False, True),
        ("5-Ver + FO-Det + 60-View(0.75) + SoftNMS", 0.75, True, True),
    ]:
        def build(sp):
            Q = []
            for bx, cf, ag_i, pa, fo in scored[sp]:
                if len(bx):
                    s = cf.copy()
                    if alpha > 0: s = s * ((1.0 - alpha) + alpha * ag_i)
                    if use_veto: s = s * (1.0 - 0.9*pa[:,1]) * (1.0 - 0.8*pa[:,2]) * (1.0 - 0.7*fo)
                    bx_c, s_c = soft_nms_decay(bx, s, 0.55, 0.35) if use_snms else (bx, s)
                    o = np.argsort(-s_c)
                    Q.append((bx_c[o], s_c[o]))
                else:
                    Q.append((bx, cf))
            return Q
        Qv, Qt = build("val"), build("test")
        rv, _ = eval_reviewed("val", Qv, thr=None)
        rt, _ = eval_reviewed("test", Qt, thr=rv["thr"])
        print(f"  {rname:42s} | Val={rv['m95']:.4f}/{rv['m50']:.4f} ({rv['tp']}/{rv['gt']} FP={rv['fp']:3d} F1={rv['f1']:.3f} @{rv['thr']:.3f}) | Test={rt['m95']:.4f}/{rt['m50']:.4f} ({rt['tp']}/{rt['gt']} FP={rt['fp']:3d} F1={rt['f1']:.3f})", flush=True)
        if best_overall is None or rv["m95"] > best_overall[0]:
            best_overall = (rv["m95"], fname, rname, Qv, Qt, rv, rt)

_, win_S = eval_reviewed("val", best_overall[3], boot=1000)
d = win_S - base_S
print(f"\n>>> EXP 16 VAL CHAMPION: {best_overall[1]} | {best_overall[2]}")
print(f"    Val  = {best_overall[5]['m95']:.4f} / {best_overall[5]['m50']:.4f} (TP={best_overall[5]['tp']}/{best_overall[5]['gt']}, FP={best_overall[5]['fp']}, F1={best_overall[5]['f1']:.3f} @{best_overall[5]['thr']:.3f})")
print(f"    Test = {best_overall[6]['m95']:.4f} / {best_overall[6]['m50']:.4f} (TP={best_overall[6]['tp']}/{best_overall[6]['gt']}, FP={best_overall[6]['fp']}, F1={best_overall[6]['f1']:.3f})")
print(f"    1,000x Val Bootstrap vs ens_v11_2: win={(d>0).mean()*100:.1f}% (95% CI {np.percentile(d,2.5):+.4f} ~ {np.percentile(d,97.5):+.4f})", flush=True)
