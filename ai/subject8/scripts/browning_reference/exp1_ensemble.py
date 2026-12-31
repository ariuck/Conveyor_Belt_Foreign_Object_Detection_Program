"""Exp 1: 갈변 전담 모델 36개를 한꺼번에 합쳐 채점한다 (학습 없음).

쓰는 법: .venv/bin/python scripts/browning_reference/exp1_ensemble.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

m106 = load("m106", "106_train_relabel_v11.py")
t = m106.t

val_st, PV = t.predict("val")
test_st, PT = t.predict("test")

print(f"Val images: {len(val_st)}, cached models: {len(PV)}")
print(f"Test images: {len(test_st)}, cached models: {len(PT)}")

# Load ground truths
G_ai, A_ai = {}, {}
for r in t.rows("manifests/kimchi_v11/browning_labels.csv"):
    if r["label"] in ("갈변", "10px 미만"):
        G_ai.setdefault(r["stem"], []).append(t.xy(r))
    elif r["label"] == "애매":
        A_ai.setdefault(r["stem"], []).append(t.xy(r))

# 5-human majority (298) & Original (229) on Test
G_5h = {}
for r in t.rows("manifests/kimchi_v11_draft/browning_labels.csv"):
    if r["kind"] == "갈변":
        G_5h.setdefault(r["stem"], []).append(t.xy(r))

G_orig = {}
W, H = 4848, 2704
for sp in ("val", "test"):
    for p in sorted((ROOT / f"data/yolo_v10/labels/{sp}").glob("*.txt")):
        for line in p.read_text().splitlines():
            parts = line.split()
            if parts and int(parts[0]) == 5:
                cx, cy, bw, bh = map(float, parts[1:5])
                G_orig.setdefault(p.stem, []).append([(cx-bw/2)*W, (cy-bh/2)*H, (cx+bw/2)*W, (cy+bh/2)*H])

# Broad human-verified GT on Test (AI 갈변 + AI 애매 + 5명 갈변)
G_broad = {}
for s in test_st:
    G_broad[s] = G_ai.get(s, []) + A_ai.get(s, [])

# Model families
RELABEL1 = [f"exp{361+i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
RELABEL2 = [f"exp{367+i}_v11_relabel2_from{361+i}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
V10_2 = list(t.BASE) if hasattr(t, "BASE") else [k for k in PV if k.startswith(("exp269","exp270","exp271","exp236","exp237","exp238"))]
FILL = [k for k in PV if k.startswith(("exp306","exp307","exp308","exp309","exp310","exp311"))]
CLEAN = list(t.CLEAN)
FAINT = [k for k in PV if k.startswith(("exp349","exp350","exp351","exp352","exp353","exp354"))]
V11_0 = [k for k in PV if k.startswith(("exp355","exp356","exp357","exp358","exp359","exp360"))]

families = {
    "v10_2 (공식 6)": [m for m in V10_2 if m in PT],
    "v10_3 (12)": [m for m in V10_2 + FILL if m in PT],
    "clean (6)": [m for m in CLEAN if m in PT],
    "faint (6)": [m for m in FAINT if m in PT],
    "v11_0 (6)": [m for m in V11_0 if m in PT],
    "relabel1 (6)": [m for m in RELABEL1 if m in PT],
    "relabel2 (6)": [m for m in RELABEL2 if m in PT],
    "clean+rel1 (12)": [m for m in CLEAN + RELABEL1 if m in PT],
    "rel1+rel2 (12)": [m for m in RELABEL1 + RELABEL2 if m in PT],
    "clean+rel1+rel2 (18)": [m for m in CLEAN + RELABEL1 + RELABEL2 if m in PT],
    "clean+faint+rel1 (18)": [m for m in CLEAN + FAINT + RELABEL1 if m in PT],
    "ALL_v11_24": [m for m in CLEAN + FAINT + RELABEL1 + RELABEL2 if m in PT],
    "ALL_36": [m for m in V10_2 + FILL + CLEAN + FAINT + RELABEL1 + RELABEL2 if m in PT],
}

far = lambda x, b: t.iou(x, t.arr(b)).max(1) if len(b) and len(x) else np.zeros(len(x))

def eval_set(st, P, models, G_map, ignore_map=None, wbf_iou=0.7):
    fused = t.b.fuse([P[m] for m in models], wbf_iou)
    g = [t.arr(G_map.get(k, [])) for k in st]
    if ignore_map is not None:
        Q = []
        for (x, c), gg, k in zip(fused, g, st):
            aa = ignore_map.get(k, [])
            if len(x) and len(aa):
                d = (far(x, aa) > 0.1) & (far(x, gg) < 0.5)
                Q.append((x[~d], c[~d]))
            else:
                Q.append((x, c))
    else:
        Q = fused
    h = t.b.hits(Q, g)
    m95, m50 = t.b.ap(h, Q, g)
    return float(m95), float(m50), Q

def photo_metrics(st, Q, G_map, thr=None):
    # Photo-level: does image have browning?
    y_true = np.array([1 if len(G_map.get(k, [])) > 0 else 0 for k in st])
    y_score = np.array([float(c.max()) if len(c) else 0.0 for _, c in Q])
    # AUROC
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) and len(neg):
        auroc = float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))
    else:
        auroc = 0.0
    if thr is None:
        best_acc, best_thr = -1, 0.2
        for th in np.linspace(0.05, 0.85, 81):
            acc = float(np.mean((y_score >= th) == y_true))
            if acc > best_acc:
                best_acc, best_thr = acc, th
        thr = best_thr
    pred = (y_score >= thr).astype(int)
    acc = float(np.mean(pred == y_true))
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    return auroc, acc, rec, prec, thr, (tp, fp, fn, tn)

print("\n=== EXPERIMENT 1: MULTI-MODEL ENSEMBLE COMPARISON ===")
print(f"{'Model Family':24s} | {'Val AI':13s} | {'Test AI 471':13s} | {'Test 5H 298':13s} | {'Test Orig 229':13s} | {'Test Photo(5H) AUC/Acc/Rec'}")
print("-" * 120)
for name, ms in families.items():
    if not ms:
        continue
    v95, v50, QV = eval_set(val_st, PV, ms, G_ai, A_ai)
    _, _, _, _, v_thr, _ = photo_metrics(val_st, QV, G_ai)
    t95, t50, QT = eval_set(test_st, PT, ms, G_ai, A_ai)
    h95, h50, QT_raw = eval_set(test_st, PT, ms, G_5h, None)
    o95, o50, _ = eval_set(test_st, PT, ms, G_orig, None)
    # Photo-level on Test (5-human GT: 67 pos, 14 neg; threshold chosen on Val!)
    auc, acc, rec, prec, _, (tp, fp, fn, tn) = photo_metrics(test_st, QT_raw, G_5h, thr=v_thr)
    print(f"{name:24s} | {v95:.4f}/{v50:.4f} | {t95:.4f}/{t50:.4f} | {h95:.4f}/{h50:.4f} | {o95:.4f}/{o50:.4f} | AUC={auc:.3f} Acc={acc:.3f} Rec={rec:.3f} ({tp}/{tp+fn}, FP={fp}/{fp+tn})")
