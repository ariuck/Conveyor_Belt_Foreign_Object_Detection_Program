"""Exp 7: 모델 1개로 쓸 평균 모델 후보를 만들어 Val · Test 로 채점한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp7_jetson_soup.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import copy
from pathlib import Path
import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "models/history/kimchi_v11"
OUT_DIR.mkdir(parents=True, exist_ok=True)

base_cfg = yaml.safe_load((ROOT / "data/yolo_v10_aug/clean_keep/data.yaml").read_text(encoding="utf-8"))
val_yaml = Path("/tmp/val_v10_soup.yaml")
test_yaml = Path("/tmp/test_v10_soup.yaml")
for yp, sp in [(val_yaml, "val"), (test_yaml, "test")]:
    yp.write_text(yaml.safe_dump({
        "path": str(ROOT / "data/yolo_v10"),
        "train": "images/train",
        "val": f"images/{sp}",
        "names": base_cfg["names"],
    }, sort_keys=False), encoding="utf-8")

def make_soup(paths_weights, out_path):
    """Weighted average of YOLO11s state_dicts (floating-point params/buffers)."""
    ckpts = [torch.load(str(p), map_location="cpu", weights_only=False) for p, _ in paths_weights]
    ws = np.array([w for _, w in paths_weights], dtype=np.float64)
    ws = ws / ws.sum()
    base = copy.deepcopy(ckpts[0])
    # Average ema or model state_dict
    key = "ema" if base.get("ema") is not None else "model"
    sds = [c[key].state_dict() if c.get(key) is not None else c["model"].state_dict() for c in ckpts]
    avg_sd = {}
    for k, v in sds[0].items():
        if v.is_floating_point():
            acc = sum(float(w) * sd[k].float() for w, sd in zip(ws, sds))
            avg_sd[k] = acc.to(v.dtype)
        else:
            avg_sd[k] = v
    base[key].load_state_dict(avg_sd)
    if key == "ema" and base.get("model") is not None:
        base["model"].load_state_dict(avg_sd)
    torch.save(base, str(out_path))
    return out_path

# Find weights
w_exp050 = ROOT / "models/final/final_best.pt"
w_v6 = [
    ROOT / "models/history/kimchi_v6/soup3_v6_cp3_seed42.pt",
    ROOT / "models/history/kimchi_v6/soup3_v6_cp3_seed123.pt",
    ROOT / "models/history/kimchi_v6/soup3_v6_cp3_seed7.pt",
]
w_v8 = sorted((ROOT / "models/history/kimchi_v8").glob("exp26[6-8]_v8_cp2_ep80_ftsyn50_*.pt"))
print("Found v6:", [p.name for p in w_v6])
print("Found v8:", [p.name for p in w_v8])

# Create candidate soups
cands = [("exp050 (현재 젯슨)", w_exp050)]
if len(w_v6) == 3:
    p_s_v6 = make_soup([(p, 1.0) for p in w_v6], OUT_DIR / "soup_v6_3seed.pt")
    cands.append(("soup_v6_3seed (18.6MB)", p_s_v6))
if len(w_v8) >= 2:
    p_s_v8 = make_soup([(p, 1.0) for p in w_v8], OUT_DIR / "soup_v8_3seed.pt")
    cands.append(("soup_v8_3seed (18.6MB)", p_s_v8))
if len(w_v6) == 3 and len(w_v8) >= 2:
    p_hyb50 = make_soup([(p, 1.0) for p in w_v6] + [(p, 1.0) for p in w_v8], OUT_DIR / "soup_jetson_hybrid50.pt")
    p_hyb70 = make_soup([(p, 0.3) for p in w_v6] + [(p, 0.7) for p in w_v8], OUT_DIR / "soup_jetson_hybrid_v8_70.pt")
    cands.append(("soup_hybrid_50_50 (18.6MB)", p_hyb50))
    cands.append(("soup_hybrid_v8_70 (18.6MB)", p_hyb70))

def eval_model(wp, yml):
    m = YOLO(str(wp))
    r = m.val(data=str(yml), imgsz=2240, batch=2, device=0, workers=0, verbose=False, plots=False)
    # r.box.maps is indexed by ALL class ids 0..6 (when class 4 is absent, maps[4] is mean)
    # Use ap_class_index + r.box.all_ap (shape [nc, 10]) for 100% exact per-class mAP50-95!
    per_cls = {int(c): float(r.box.all_ap[i].mean()) for i, c in enumerate(r.box.ap_class_index)}
    fo5 = float(np.mean([per_cls[c] for c in (0, 1, 2, 3, 6) if c in per_cls]))
    all6 = float(np.mean([per_cls[c] for c in (0, 1, 2, 3, 5, 6) if c in per_cls]))
    return all6, float(r.box.map50), fo5, per_cls

print("\n=== EXPERIMENT 7: JETSON SINGLE-MODEL SOUP (18.6MB, 0% SPEED OVERHEAD) ===")
print(f"{'Model':28s} | {'Val All6/m50/Brwn':22s} | {'Test All6/m50':15s} | {'Test FO5':8s} | {'Leaf':6s} | {'Plas':6s} | {'Brch':6s} | {'Bug':6s} | {'Brwn':6s}")
print("-" * 125)
for name, wp in cands:
    va6, vam50, _, vpc = eval_model(wp, val_yaml)
    ta6, tam50, tfo5, tpc = eval_model(wp, test_yaml)
    print(
        f"{name:28s} | {va6:.4f}/{vam50:.4f}/{vpc.get(5,0):.4f} | "
        f"{ta6:.4f}/{tam50:.4f}  | {tfo5:.4f}   | "
        f"{tpc.get(0,0):.4f} | {tpc.get(1,0):.4f} | {tpc.get(2,0):.4f} | {tpc.get(3,0):.4f} | {tpc.get(5,0):.4f}",
        flush=True,
    )
