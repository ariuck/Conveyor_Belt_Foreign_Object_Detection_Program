"""Exp 15: 고친 라벨로 다시 학습한 이물 모델을 뒤집기 · 2880 입력 · 원본 조각과 섞어, 지금 최종 · 서비스 모델과 비교한다. GPU 필요.

    .venv/bin/python scripts/136_foreign_flip_scale_v10.py    → 화면 출력 (저장한 결과: reports/exp15_foreign_flip_scale.txt)
학습은 하지 않는다. scripts/134 의 평균 모델과 scripts/70 의 예측 파일이 있어야 한다. 예측은 data/yolo_v10_cache/exp15_fo_cache.pkl 에 저장해 다시 쓴다.
바꾸는 기준은 scripts/134 와 같다. 후보 18개 중 Val 최고를 봤고, 세 기준을 모두 넘은 후보가 없어 모델을 바꾸지 않았다.
"""
import importlib.util
import os
import pickle
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

def load_mod(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

m134 = load_mod("m134", "134_retrain_reviewed_v10.py")
b56 = load_mod("b56", "56_browning_search_v10.py")
from src import registry
from src.ensemble import replace_class, tile_windows
from src.fusion import flip_images, unflip_boxes, weighted_box_fusion as wbf

W_IMG, H_IMG = 4848, 2704
FO_CLS = {0, 1, 2, 3, 6}

def letterbox_tensor(im, imgsz):
    h0, w0 = im.shape[:2]
    r = imgsz / max(h0, w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    res = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    # pad to multiple of 32
    pw = (32 - nw % 32) % 32
    ph = (32 - nh % 32) % 32
    dw, dh = pw // 2, ph // 2
    padded = cv2.copyMakeBorder(res, dh, ph - dh, dw, pw - dw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    t_im = torch.from_numpy(padded[..., ::-1].transpose(2, 0, 1).copy()).cuda().float().unsqueeze(0) / 255.0
    return t_im, r, dw, dh, padded.shape[0], padded.shape[1]

@torch.inference_mode()
def infer_full_flips(net, im, imgsz, flips=("none", "h", "v", "hv")):
    h0, w0 = im.shape[:2]
    x, r, dw, dh, ph, pw = letterbox_tensor(im, imgsz)
    out = {}
    for f in flips:
        raw = net(flip_images(x, f))
        raw = raw[0] if isinstance(raw, (tuple, list)) else raw
        o = non_max_suppression(raw, 0.001, 0.7, max_det=300)[0].cpu()
        if len(o):
            o = o[torch.isin(o[:, 5].long(), torch.tensor([0, 1, 2, 3, 6]))]
        if len(o):
            o[:, :4] = unflip_boxes(o[:, :4], f, ph, pw)
            o[:, [0, 2]] = (o[:, [0, 2]] - dw) / r
            o[:, [1, 3]] = (o[:, [1, 3]] - dh) / r
            bx = np.clip(o[:, :4].numpy(), 0, [w0, h0, w0, h0]).astype(np.float32)
            cf = o[:, 4].numpy().astype(np.float32)
            cl = o[:, 5].numpy().astype(int)
            out[f] = (bx, cf, cl)
        else:
            out[f] = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))
    return out

@torch.inference_mode()
def infer_native_tiles_fo(net, im, tile=1408):
    h0, w0 = im.shape[:2]
    wins = tile_windows(w0, h0, tile)
    xs = np.stack([im[y:y+tile, a:a+tile] for a, y in wins])
    x = torch.from_numpy(xs[..., ::-1].transpose(0, 3, 1, 2).copy()).cuda().float() / 255.0
    raw = torch.cat([r[0] if isinstance(r, (tuple, list)) else r for r in (net(q) for q in x.split(4))])
    found = []
    for o, (a, y) in zip(non_max_suppression(raw, 0.001, 0.7, max_det=300), wins):
        o = o.cpu()
        o = o[torch.isin(o[:, 5].long(), torch.tensor([0, 1, 2, 3, 6]))]
        if len(o):
            o[:, :4] = o[:, :4].clamp(0, tile) + torch.tensor([a, y, a, y])
            found.append(o)
    if found:
        o = torch.cat(found)
        o = o[batched_nms(o[:, :4], o[:, 4], o[:, 5], 0.6)[:300]].numpy()
        bx = np.clip(o[:, :4], 0, [w0, h0, w0, h0]).astype(np.float32)
        return (bx, o[:, 4].astype(np.float32), o[:, 5].astype(int))
    return (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))

FIXALL = m134.AVG["fixall"]       # 3 models: avg_v10_fixall_seed123, 7, 42
FIXHELP = m134.AVG["fixhelper"]   # 3 models: avg_v10_fixhelper_seed123, 7, 42
FIXFRAG = m134.AVG["fixfrag"]     # 3 models: avg_v10_fixfrag_seed123, 7, 42
OLD3 = m134.OLD                   # 3 models: soup3_v6_cp3_seed123, 7, 42
HELP3 = m134.HELPER               # 3 models: exp266, 267, 268

cache_path = ROOT / "data/yolo_v10_cache/exp15_fo_cache.pkl"
C = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {"val": {}, "test": {}}

NEED_2240_4WAY = list(dict.fromkeys(FIXALL + FIXHELP + FIXFRAG + HELP3))
NEED_2880_2WAY = list(dict.fromkeys(FIXALL + FIXFRAG))
NEED_T1408 = list(dict.fromkeys(FIXALL + FIXFRAG))

for sp in ("val", "test"):
    files = sorted((ROOT / f"data/yolo_v10/images/{sp}").glob("*.jpg"))
    stems = [f.stem for f in files]
    # Check which models need anything
    todo_models = set()
    for m in NEED_2240_4WAY:
        if (m, "2240_h") not in C[sp]: todo_models.add(m)
    for m in NEED_2880_2WAY:
        if (m, "2880_none") not in C[sp]: todo_models.add(m)
    for m in NEED_T1408:
        if (m, "t1408_none") not in C[sp]: todo_models.add(m)
    if not todo_models:
        continue
    print(f"Loading {len(files)} {sp} images into RAM for {len(todo_models)} models...", flush=True)
    imgs = [cv2.imread(str(f)) for f in files]
    for m_name in sorted(todo_models):
        t0 = time.time()
        w = registry.find_weight(m_name)
        net = load_checkpoint(str(w), device="cpu")[0].float().fuse(verbose=False).eval().cuda()
        if m_name in NEED_2240_4WAY and (m_name, "2240_h") not in C[sp]:
            res = {f: {} for f in ("none", "h", "v", "hv")}
            for st, im in zip(stems, imgs):
                r = infer_full_flips(net, im, 2240, ("none", "h", "v", "hv"))
                for f in res: res[f][st] = r[f]
            for f in res: C[sp][(m_name, f"2240_{f}")] = res[f]
        if m_name in NEED_2880_2WAY and (m_name, "2880_none") not in C[sp]:
            res = {f: {} for f in ("none", "h")}
            for st, im in zip(stems, imgs):
                r = infer_full_flips(net, im, 2880, ("none", "h"))
                for f in res: res[f][st] = r[f]
            for f in res: C[sp][(m_name, f"2880_{f}")] = res[f]
        if m_name in NEED_T1408 and (m_name, "t1408_none") not in C[sp]:
            res = {}
            for st, im in zip(stems, imgs):
                res[st] = infer_native_tiles_fo(net, im, 1408)
            C[sp][(m_name, "t1408_none")] = res
        del net; torch.cuda.empty_cache()
        pickle.dump(C, open(cache_path, "wb"))
        print(f"  [{sp}] {m_name} done in {time.time()-t0:.1f}s", flush=True)
    del imgs

# Load official cached 2240 predictions for baseline comparison
OFF_F = {n: pickle.load(open(m134.m71.CACHE / f"fo_{n}.pkl", "rb"))["pred"] for n in dict.fromkeys(OLD3 + HELP3 + FIXALL + FIXHELP + FIXFRAG)}

# Exact evaluator matching 134_retrain_reviewed_v10.py + size buckets (<60, 60-200, >=200)
m_tr_v, G_val = m134.truth("val")
m_tr_t, G_test = m134.truth("test")
AP = m_tr_v.B.load_ap()
SHIFT = np.array([-0.46, -0.84, -0.75, -0.95], dtype=np.float32)

def eval_fo(sp, P_dict, boot=0):
    m_tr, G = (m_tr_v, G_val) if sp == "val" else (m_tr_t, G_test)
    ks = list(G["원래"])
    r, S = {}, None
    for lab, g in G.items():
        D = {}
        for c in m_tr.B.CLS:
            p = [(P_dict[k][0][P_dict[k][2] == c], P_dict[k][1][P_dict[k][2] == c].astype(np.float32)) for k in ks]
            q = [np.asarray(g[k][0])[g[k][1] == c].astype(np.float32) for k in ks]
            D[c] = AP.hits(p, q), p, q
        one = lambda c, o, D=D: AP.ap(*([x[i] for i in o] for x in D[c]))[0] if sum(len(D[c][2][i]) for i in o) else np.nan
        A = {c: float(one(c, range(len(ks)))) for c in m_tr.B.CLS}
        r[lab] = float(np.mean(list(A.values())))
        if lab == "확인":
            r["cls"] = {m_tr.B.CLS[c]: v for c, v in A.items()}
            if boot > 0:
                rng = np.random.default_rng(0)
                S = np.array([np.nanmean([one(c, o) for c in m_tr.B.CLS]) for o in (rng.integers(0, len(ks), len(ks)) for _ in range(boot))])
            fo = [np.asarray(g[k][0])[g[k][1] != 5] for k in ks]
            F = [m_tr.B.found(d[0][d[1] >= 0.25], x) for d, x in zip((m_tr.B.one_name(*P_dict[k]) for k in ks), fo)]
            r["tp"] = int(sum((f >= 0).sum() for f in F))
            r["fp"] = int(sum((f < 0).sum() for f in F))
            r["n"] = sum(map(len, fo))
            # Size breakdown (<60, 60-200, >=200)
            s_hit = [0, 0, 0]; s_tot = [0, 0, 0]
            for f_arr, x_arr in zip(F, fo):
                matched = set(int(z) for z in f_arr if z >= 0)
                for gi, box in enumerate(x_arr):
                    sz = max(box[2] - box[0], box[3] - box[1])
                    bi = 0 if sz < 60 else (1 if sz < 200 else 2)
                    s_tot[bi] += 1
                    if gi in matched: s_hit[bi] += 1
            r["sizes"] = list(zip(s_hit, s_tot))
    return r, S

def filter_small(pred, max_side=200.0, conf_scale=1.0):
    bx, cf, cl = pred
    if len(bx) == 0: return pred
    sz = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1])
    keep = sz <= max_side
    return (bx[keep], cf[keep] * conf_scale, cl[keep])

def build_ensemble(sp, view_list, helper_views=None, small_tile_views=None, tile_max_side=180.0, tile_w=0.6, use_shift=True, wbf_iou=0.7):
    ks = list((G_val if sp == "val" else G_test)["원래"])
    out = {}
    for k in ks:
        base_preds = [OFF_F[m][(sp, k)] if vk == "off" else C[sp][(m, vk)][k] for m, vk in view_list]
        x, s, c = wbf(base_preds, wbf_iou, 300)
        if helper_views:
            h_preds = [OFF_F[m][(sp, k)] if vk == "off" else C[sp][(m, vk)][k] for m, vk in helper_views]
            only0 = [tuple(np.asarray(v)[np.asarray(p[2]) == 0] for v in p) for p in base_preds + h_preds]
            x, s, c = replace_class((x, s, c), wbf(only0, 0.8, 300), 0)
        if small_tile_views:
            # Fuse ONLY small boxes from native 1408 tiles with base predictions using soft boost / WBF!
            t_preds = [filter_small(C[sp][(m, vk)][k], tile_max_side, 1.0) for m, vk in small_tile_views]
            tx, ts, tc = wbf(t_preds, 0.65, 300)
            # Combine full-image (x,s,c) and small-tile (tx, ts*tile_w, tc): keep full-image boxes intact,
            # boost matched small boxes or add unmatched small detections!
            if len(tx):
                # Merge via weighted box fusion only for boxes with max_side <= tile_max_side, OR union + NMS
                # Better: run WBF on [full, tile_scaled] ONLY for small boxes, keep large boxes untouched!
                sz_f = np.maximum(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]) if len(x) else np.zeros(0)
                big_m = sz_f > tile_max_side
                sm_m = ~big_m
                sx, ss, sc = wbf([(x[sm_m], s[sm_m], c[sm_m]), (tx, ts * tile_w, tc)], 0.65, 300)
                # Rescale WBF score because wbf divides by n_models=2: restore to [0,1] scale
                ss = np.clip(ss * (2.0 / (1.0 + tile_w)), 0.0, 1.0)
                x = np.concatenate([x[big_m], sx], 0)
                s = np.concatenate([s[big_m], ss], 0)
                c = np.concatenate([c[big_m], sc], 0)
        if use_shift and len(x):
            x = np.clip(np.asarray(x, np.float32).reshape(-1, 4) + SHIFT, 0, [W_IMG, H_IMG, W_IMG, H_IMG])
        out[k] = (np.asarray(x, np.float32).reshape(-1, 4), np.asarray(s, np.float32), np.asarray(c, int))
    return out

# === CANDIDATES (STRICTLY EVALUATED ON VAL FIRST!) ===
CANDS = [
    ("BASE: ens_v11_2 (지금 최종 6개)", [(m,"off") for m in OLD3], [(m,"off") for m in HELP3], None, 180, 0.6, True),
    ("BASE-SVC: ens_soup3 (지금 서비스 3개)", [(m,"off") for m in OLD3], None, None, 180, 0.6, False),
    ("JETSON-BASE: exp268 (단일 1개)", [(HELP3[1],"2240_none")], None, None, 180, 0.6, False),
    ("JETSON-CAND1: avg_fixall_s42 (단일 1개)", [(FIXALL[2],"2240_none")], None, None, 180, 0.6, False),
    ("JETSON-CAND2: avg_fixhelper_s7 (단일 1개)", [(FIXHELP[1],"2240_none")], None, None, 180, 0.6, False),
    ("JETSON-CAND3: exp268 2-way Flip TTA", [(HELP3[1],"2240_none"), (HELP3[1],"2240_h")], None, None, 180, 0.6, False),
    ("JETSON-CAND4: avg_fixall_s42 2-way Flip TTA", [(FIXALL[2],"2240_none"), (FIXALL[2],"2240_h")], None, None, 180, 0.6, False),
    ("SVC-1: avg_fixall 3개 (2240 none)", [(m,"2240_none") for m in FIXALL], None, None, 180, 0.6, False),
    ("SVC-2: avg_fixall 3개 + 2-way Flip TTA", [(m,v) for m in FIXALL for v in ("2240_none","2240_h")], None, None, 180, 0.6, False),
    ("SVC-3: avg_fixall 3개 + 4-way Flip TTA", [(m,v) for m in FIXALL for v in ("2240_none","2240_h","2240_v","2240_hv")], None, None, 180, 0.6, False),
    ("FIN-1: avg_fixall(3)+fixhelper(3) 2240 none", [(m,"2240_none") for m in FIXALL], [(m,"2240_none") for m in FIXHELP], None, 180, 0.6, True),
    ("FIN-2: avg_fixall(3)+fixhelper(3) 4-way TTA", [(m,v) for m in FIXALL for v in ("2240_none","2240_h","2240_v","2240_hv")], [(m,v) for m in FIXHELP for v in ("2240_none","2240_h","2240_v","2240_hv")], None, 180, 0.6, True),
    ("FIN-3: fixall+fixfrag(6)+fixhelper(3) 2240 none", [(m,"2240_none") for m in FIXALL+FIXFRAG], [(m,"2240_none") for m in FIXHELP], None, 180, 0.6, True),
    ("FIN-4: fixall+fixfrag(6)+fixhelper(3) 4-way TTA", [(m,v) for m in FIXALL+FIXFRAG for v in ("2240_none","2240_h","2240_v","2240_hv")], [(m,v) for m in FIXHELP for v in ("2240_none","2240_h","2240_v","2240_hv")], None, 180, 0.6, True),
    ("FIN-5: fixall+fixfrag(2240+2880) + fixhelper 4-way", [(m,v) for m in FIXALL+FIXFRAG for v in ("2240_none","2240_h","2240_v","2240_hv","2880_none","2880_h")], [(m,v) for m in FIXHELP for v in ("2240_none","2240_h","2240_v","2240_hv")], None, 180, 0.6, True),
    ("FIN-6: FIN-4 + Native t1408 SmallTile (<=180,w=0.5)", [(m,v) for m in FIXALL+FIXFRAG for v in ("2240_none","2240_h","2240_v","2240_hv")], [(m,v) for m in FIXHELP for v in ("2240_none","2240_h","2240_v","2240_hv")], [(m,"t1408_none") for m in FIXALL+FIXFRAG], 180, 0.5, True),
    ("FIN-7: FIN-5 + Native t1408 SmallTile (<=160,w=0.4)", [(m,v) for m in FIXALL+FIXFRAG for v in ("2240_none","2240_h","2240_v","2240_hv","2880_none","2880_h")], [(m,v) for m in FIXHELP for v in ("2240_none","2240_h","2240_v","2240_hv")], [(m,"t1408_none") for m in FIXALL+FIXFRAG], 160, 0.4, True),
    ("FIN-8: ALL9 (fixall+fixfrag+fixhelper 4way+2880)", [(m,v) for m in FIXALL+FIXFRAG+FIXHELP for v in ("2240_none","2240_h","2240_v","2240_hv")] + [(m,v) for m in FIXALL+FIXFRAG for v in ("2880_none","2880_h")], None, None, 180, 0.6, True),
]

print("\n=== EXPERIMENT 15: FOREIGN OBJECT VAL EVALUATION (104 imgs, 원래 / 확인) ===", flush=True)
val_results = {}
for name, vl, hl, tl, tmax, tw, us in CANDS:
    Pv = build_ensemble("val", vl, hl, tl, tmax, tw, us)
    rv, _ = eval_fo("val", Pv, boot=0)
    val_results[name] = (rv, (vl, hl, tl, tmax, tw, us))
    cl = rv["cls"]
    sz_str = " ".join(f"{a}/{b}" for a, b in rv["sizes"])
    print(f"  {name:51s} | 확인={rv['확인']:.4f} 원래={rv['원래']:.4f} | 잎={cl['잎/종이']:.3f} 플={cl['플라스틱']:.3f} 가={cl['나뭇가지']:.3f} 벌={cl['벌레']:.3f} 파={cl['파/고추']:.3f} | TP={rv['tp']}/{rv['n']} FP={rv['fp']:2d} | sz={sz_str}", flush=True)

# Pick top Val winners in each tier + 1000x Bootstrap vs BASE!
_, base_fin_S = eval_fo("val", build_ensemble("val", *val_results["BASE: ens_v11_2 (지금 최종 6개)"][1]), boot=1000)
_, base_svc_S = eval_fo("val", build_ensemble("val", *val_results["BASE-SVC: ens_soup3 (지금 서비스 3개)"][1]), boot=1000)

fin_cands = [k for k in val_results if k.startswith("FIN-")]
best_fin = max(fin_cands, key=lambda k: val_results[k][0]["확인"])
svc_cands = [k for k in val_results if k.startswith("SVC-")]
best_svc = max(svc_cands, key=lambda k: val_results[k][0]["확인"])

print("\n=== VAL 1,000x BOOTSTRAP VS OFFICIAL BASELINES ===", flush=True)
for label, cand_name, b_S in [("최종 후보 vs ens_v11_2", best_fin, base_fin_S), ("서비스 후보 vs ens_soup3", best_svc, base_svc_S)]:
    _, c_S = eval_fo("val", build_ensemble("val", *val_results[cand_name][1]), boot=1000)
    d = c_S - b_S
    print(f"  [{label}] {cand_name}: win={(d>0).mean()*100:.1f}% (95% CI {np.percentile(d,2.5):+.4f} ~ {np.percentile(d,97.5):+.4f})", flush=True)

print("\n=== TEST EVALUATION (81 imgs — OFFICIAL BASELINES & VAL WINNERS + KEY ARMS) ===", flush=True)
test_show = list(dict.fromkeys([
    "BASE: ens_v11_2 (지금 최종 6개)",
    "BASE-SVC: ens_soup3 (지금 서비스 3개)",
    "JETSON-BASE: exp268 (단일 1개)",
    "JETSON-CAND1: avg_fixall_s42 (단일 1개)",
    "JETSON-CAND2: avg_fixhelper_s7 (단일 1개)",
    "JETSON-CAND4: avg_fixall_s42 2-way Flip TTA",
    best_svc,
    best_fin,
    "FIN-4: fixall+fixfrag(6)+fixhelper(3) 4-way TTA",
    "FIN-5: fixall+fixfrag(2240+2880) + fixhelper 4-way",
    "FIN-6: FIN-4 + Native t1408 SmallTile (<=180,w=0.5)",
    "FIN-7: FIN-5 + Native t1408 SmallTile (<=160,w=0.4)",
    "FIN-8: ALL9 (fixall+fixfrag+fixhelper 4way+2880)",
]))
for name in test_show:
    Pt = build_ensemble("test", *val_results[name][1])
    rt, _ = eval_fo("test", Pt, boot=0)
    cl = rt["cls"]
    sz_str = " ".join(f"{a}/{b}" for a, b in rt["sizes"])
    print(f"  {name:51s} | 확인={rt['확인']:.4f} 원래={rt['원래']:.4f} | 잎={cl['잎/종이']:.3f} 플={cl['플라스틱']:.3f} 가={cl['나뭇가지']:.3f} 벌={cl['벌레']:.3f} 파={cl['파/고추']:.3f} | TP={rt['tp']}/{rt['n']} FP={rt['fp']:2d} | sz={sz_str}", flush=True)
