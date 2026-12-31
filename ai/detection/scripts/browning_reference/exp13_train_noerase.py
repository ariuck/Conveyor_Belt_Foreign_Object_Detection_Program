"""Exp 13: exp375 · exp376 · exp377 을 학습하고 6가지 예측을 exp13_fp32_cache.pkl 에 저장한다.

쓰는 법: .venv/bin/python scripts/browning_reference/exp13_train_noerase.py
참고 점수다. 순서와 조건은 docs/project/experiment_next.md 에 있다.
"""
import importlib.util
import shutil
import os
import pickle
import sys
import time
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/yolo_v10_cache/browning_reference"  # Git 에 없음. 처음에 만들어진다
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

b = load("b56", "56_browning_search_v10.py")
DATA_YAML = ROOT / "data/yolo_v10_aug/relabel12/data.yaml"
T = 1408

SPECS = [
    dict(
        name="exp375_v11_noerase_from362_seed123",
        start=ROOT / "models/history/kimchi_v11/exp362_v11_relabel_from335_seed123.pt",
        seed=123, epochs=6, lr0=0.00015, scale=0.25, box=7.5, dfl=1.5,
        hsv_h=0.025, hsv_s=0.6, hsv_v=0.6,
    ),
    dict(
        name="exp376_v11_noerase_from363_seed7",
        start=ROOT / "models/history/kimchi_v11/exp363_v11_relabel_from336_seed7.pt",
        seed=7, epochs=6, lr0=0.00015, scale=0.25, box=7.5, dfl=1.5,
        hsv_h=0.025, hsv_s=0.6, hsv_v=0.6,
    ),
    dict(
        name="exp377_v11_boxprec_from364_seed42",
        start=ROOT / "models/history/kimchi_v11/exp364_v11_relabel_from337_seed42.pt",
        seed=42, epochs=6, lr0=0.00015, scale=0.20, box=10.5, dfl=2.0,
        hsv_h=0.02, hsv_s=0.5, hsv_v=0.5,
    ),
]

val_st = sorted(p.stem for p in (ROOT / "data/yolo_v10/images/val").glob("*.jpg"))
test_st = sorted(p.stem for p in (ROOT / "data/yolo_v10/images/test").glob("*.jpg"))
cache_path = CACHE / "exp13_fp32_cache.pkl"
C = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {"val_st": val_st, "test_st": test_st, "val": {}, "test": {}}

for spc in SPECS:
    name = spc["name"]
    best_pt = ROOT / "models/history/kimchi_v11" / f"{name}.pt"
    if not best_pt.exists():
        t0 = time.time()
        print(f"\n=== Training {name} (box={spc['box']}, dfl={spc['dfl']}, scale={spc['scale']}, erasing=0.0) ===", flush=True)
        y = YOLO(str(spc["start"]))
        y.train(
            data=str(DATA_YAML),
            epochs=spc["epochs"], imgsz=T, batch=4, device=0, seed=spc["seed"], workers=0,
            lr0=spc["lr0"], lrf=0.05, warmup_epochs=1, cos_lr=True,
            erasing=0.0, scale=spc["scale"], box=spc["box"], dfl=spc["dfl"],
            hsv_h=spc["hsv_h"], hsv_s=spc["hsv_s"], hsv_v=spc["hsv_v"],
            flipud=0.5, fliplr=0.5, mosaic=0.3, close_mosaic=2,
            project=str(ROOT / "runs"), name=name, exist_ok=True, verbose=False,
        )
        shutil.copy2(ROOT / "runs" / name / "weights/best.pt", best_pt)  # 학습 결과를 Git 에 올리는 자리로 옮긴다
        del y; torch.cuda.empty_cache()
        print(f"Finished training {name} in {(time.time()-t0)/60:.1f} min -> {best_pt}", flush=True)
    else:
        print(f"Already trained: {best_pt}", flush=True)

    for sp, stems in [("val", val_st), ("test", test_st)]:
        if name in C[sp]:
            continue
        t0 = time.time()
        net = load_checkpoint(str(best_pt), device="cpu")[0].float().fuse(verbose=False).eval().cuda()
        views = {k: [] for k in ("t1408_none", "t1408_h", "t1408_v", "t1408_hv", "t1120u_none", "t1120u_h")}
        for st in stems:
            im = cv2.imread(str(ROOT / f"data/yolo_v10/images/{sp}/{st}.jpg"))
            r1 = b.look(net, im, "t1408", ("none", "h", "v", "hv"))
            for fl in ("none", "h", "v", "hv"):
                views[f"t1408_{fl}"].append(r1[fl])
            r2 = b.look(net, im, "t1120u", ("none", "h"))
            for fl in ("none", "h"):
                views[f"t1120u_{fl}"].append(r2[fl])
        C[sp][name] = views
        del net; torch.cuda.empty_cache()
        pickle.dump(C, open(cache_path, "wb"))
        print(f"  [{sp}] Cached exact FP32 6-view for {name} in {time.time()-t0:.1f}s", flush=True)

print("\nALL EXP 13 MODELS TRAINED & CACHED IN PURE FP32!", flush=True)
