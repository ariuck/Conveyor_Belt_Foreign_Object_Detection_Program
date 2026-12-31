"""Jetson 에 올릴 가벼운 모델을 Val 로만 고른다. 같은 모델 1개를 입력 크기만 바꿔 정확도를 비교한다.

    .venv/bin/python scripts/130_jetson_lite.py size [모델 ...]   크기별 Val 예측 저장 (data/yolo_v10_cache/lite_*.pkl, GPU)
    .venv/bin/python scripts/130_jetson_lite.py table            표 → reports/jetson_lite_val.csv
    .venv/bin/python scripts/130_jetson_lite.py train exp380     작은 입력에 맞춰 이어 학습 (TRAIN 표, GPU)
    .venv/bin/python scripts/130_jetson_lite.py int8 모델 크기     ONNX · INT8 로 바꿔 실제 추론 코드(ai-server/jetson/onnx_detector.py)로 채점 → reports/jetson_lite_int8.csv (CPU)
    .venv/bin/python scripts/130_jetson_lite.py speed            변환한 파일의 추론 시간. 다른 작업이 없을 때 잰다 (CPU 6스레드)
int8 · speed 에는 onnx==1.24.0 과 ai-server/jetson/requirements-onnx.txt 가 더 필요하다.

채택 기준 (학습 전에 정함): INT8 로 바꾼 뒤 지금 Jetson 모델(exp050 · 2240 · ONNX)과 비교해
  ① 이물 5종 mAP50-95 하락 0.5%p 이내 ② 서비스 기준 0.25 에서 찾은 이물 감소 5개 이내.
점수는 v10 Val 104장이다. 판정 기준은 줄마다 F1 이 가장 높은 값으로 정한다. Test 는 고른 뒤에 한 번만 본다.
"""
import csv
import importlib.util
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("b70", HERE / "70_compare_foreign_objects_v10.py")
B = importlib.util.module_from_spec(_s)
_s.loader.exec_module(B)      # 경로 설정과 채점 함수를 함께 쓴다

SIZES = (2240, 1920, 1600, 1280, 960)
MODELS = ["exp050_v5_s_imgsz2240_aug_seed2", "exp201_v6_cp3_seed7", *B.SOUP, "exp266_v8_cp2_ep80_ftsyn50_seed42",
          "exp267_v8_cp2_ep80_ftsyn50_seed123", "exp268_v8_cp2_ep80_ftsyn50_seed7", "soup_v8_samebasin_263_266"]


# 이어 학습: soup3 모델에서 시작해 입력만 줄인다. 데이터 · lr0 · 증강은 exp296~298 과 같고 20 epoch
TRAIN = {"exp380": ("exp380_v10_in1600_from_soup3_seed42", "soup3_v6_cp3_seed42", 1600, 42)}     # 기준에 크게 못 미쳐 다른 seed 는 학습하지 않음


def train(keys):
    from src.train_detector import train_detector
    data = B.ROOT / "data/yolo_v10_aug/exp298_v10_soup3cp3_ftsyn50_seed42.yaml"      # 실제 659장 + 반점 합성 50장 (세 seed 모두 같은 목록)
    for k in keys:
        name, start, imgsz, seed = TRAIN[k]
        train_detector(str(weight(start)), str(data), epochs=20, imgsz=imgsz, batch=4, seed=seed, project=str(B.ROOT / "runs"), name=name,
                       optimizer="AdamW", lr0=0.0002, workers=4, warmup_epochs=0, hsv_v=0.6, flipud=0.5, close_mosaic=10)


def weight(name):
    from src import registry
    hit = [*(B.ROOT / "models/history").rglob(f"{name}.pt"), *(B.ROOT / "runs").glob(f"{name}/weights/best.pt")]
    return hit[0] if hit else registry.find_weight(name)


def size(names=None, sizes=SIZES):
    from src.ensemble import EnsembleDetector
    jobs = [(n, s) for n in (names or MODELS) for s in sizes if not (B.CACHE / f"lite_{n}_{s}.pkl").exists()]
    dets = {j: EnsembleDetector([weight(j[0])], j[1], ["none"]) for j in jobs}
    out, a = {j: {} for j in jobs}, time.time()
    with ThreadPoolExecutor(8) as ex:
        files = B.photos("val")
        for k in range(0, len(files), 8):
            for p, im in zip(files[k:k + 8], ex.map(lambda f: cv2.imread(str(f)), files[k:k + 8])):
                for j, d in dets.items():
                    out[j][p.stem] = tuple(np.asarray(x) for x in d.predict_raw(im)[:3])
            print(f"{min(k + 8, len(files))}/{len(files)} · {time.time() - a:.0f}초", flush=True)
    for (n, s), v in out.items():
        pickle.dump(v, open(B.CACHE / f"lite_{n}_{s}.pkl", "wb"))


def val_truth():
    return {p.stem: g for p, g in zip(B.photos("val"), pickle.load(open(B.CACHE / "gt_all.pkl", "rb")))}


def score(pred, G, ap, thr=None):
    """이물 5종 점수 (갈변은 따로). thr 이 없으면 F1 이 가장 높은 기준을 찾는다"""
    keys, A = list(G), {}
    for c in (*B.CLS, 5):
        P = [(pred[k][0][pred[k][2] == c].astype(np.float32), pred[k][1][pred[k][2] == c]) for k in keys]
        g = [G[k][0][G[k][1] == c].astype(np.float32) for k in keys]
        A[c] = ap.ap(ap.hits(P, g), P, g)
    fo = [G[k][0][G[k][1] != 5] for k in keys]
    D = [B.one_name(*pred[k]) for k in keys]
    F = [B.found(d[0], g) for d, g in zip(D, fo)]
    S, H, n = np.concatenate([d[1] for d in D]), np.concatenate(F) >= 0, sum(map(len, fo))
    if thr is None:
        ts = np.arange(0.05, 0.95, 0.01)
        thr = float(max(ts, key=lambda t: 2 * H[S >= t].sum() / ((S >= t).sum() + n)))
    at = lambda t: (int(H[S >= t].sum()), int((S >= t).sum() - H[S >= t].sum()))  # noqa: E731
    return {"이물 mAP50-95": np.mean([A[c][0] for c in B.CLS]), "이물 mAP50": np.mean([A[c][1] for c in B.CLS]),
            **{B.CLS[c]: A[c][0] for c in B.CLS}, "갈변": A[5][0], "기준": thr, "찾음": f"{at(thr)[0]}/{n}", "틀린 표시": at(thr)[1],
            "0.25 찾음": f"{at(0.25)[0]}/{n}", "0.25 틀린 표시": at(0.25)[1]}


def files(name, imgsz):
    d = B.ROOT / "data/yolo_v10_cache/onnx"
    d.mkdir(exist_ok=True)
    return d / f"{name}.onnx", d / f"{name}_{imgsz}_int8.onnx"


def make_int8(name, imgsz):
    """Conv 와 그 사이 연산만 8비트로 바꾼다. 마지막 검출층은 좌표와 확신도를 다루므로 32비트로 남긴다"""
    import shutil
    import tempfile

    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from jetson.onnx_detector import fit_to_input
    from ultralytics import YOLO
    fp32, int8 = files(name, imgsz)
    with tempfile.TemporaryDirectory() as tmp:
        if not fp32.exists():      # deploy/jetson/export_onnx.py 와 같은 설정
            pt = shutil.copy(weight(name), f"{tmp}/{name}.pt")
            shutil.move(YOLO(pt).export(format="onnx", imgsz=2240, dynamic=True, simplify=False, opset=20, device="cpu"), fp32)
        if int8.exists():
            return
        ready = f"{tmp}/ready.onnx"
        quant_pre_process(str(fp32), ready, skip_symbolic_shape=True)
        photos = iter(sorted((B.ROOT / "data/yolo_v10/images/train").glob("*.jpg"))[::33][:20])     # 값의 범위를 재는 사진. Val · Test 는 쓰지 않는다

        class Reader(CalibrationDataReader):
            def get_next(self):
                p = next(photos, None)
                if p is None:
                    return None
                x = fit_to_input(cv2.imread(str(p)), imgsz)[0][:, :, ::-1].transpose(2, 0, 1)[None]
                return {"images": np.ascontiguousarray(x, np.float32) / 255}
        quantize_static(ready, str(int8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        op_types_to_quantize=["Conv", "Concat", "MaxPool", "Resize", "Add", "Split", "Mul", "Sigmoid"],
                        nodes_to_exclude=[n.name for n in onnx.load(ready).graph.node if "/model.23/" in n.name])


def int8(name, imgsz, split="val", threads=5):
    import onnxruntime as ort
    sys.path.insert(0, str(B.ROOT.parents[1] / "ai-server"))
    from jetson.onnx_detector import OnnxDetector
    make_int8(name, imgsz)
    for kind, f in zip(("fp32", "int8"), files(name, imgsz)):
        out = B.CACHE / f"onnx_{split}_{name}_{imgsz}_{kind}.pkl"
        if out.exists():
            continue
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        det, pred = OnnxDetector(f, imgsz, 0.001), {}
        det.session = ort.InferenceSession(str(f), o, providers=["CPUExecutionProvider"])
        for p in B.photos(split):
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            r = det.predict(im)
            pred[p.stem] = (np.array([x[2] for x in r], float).reshape(-1, 4) * (w, h, w, h), np.array([x[1] for x in r]), np.array([x[0] for x in r], int))
        pickle.dump(pred, open(out, "wb"))


def int8_table():
    ap, G, rows = B.load_ap(), val_truth(), []
    for f in B.CACHE.glob("onnx_val_*.pkl"):
        name, s, kind = f.stem[9:].rsplit("_", 2)
        rows.append({"모델": name, "입력": int(s), "형식": kind, **{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                                                               for k, v in score(pickle.load(open(f, "rb")), G, ap).items()}})
    rows.sort(key=lambda r: (-r["입력"], r["모델"], r["형식"]))
    with open(B.ROOT / "reports/jetson_lite_int8.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)
    for r in rows:
        print(" | ".join(str(v) for v in r.values()))


def speed():
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 6      # Jetson Orin Nano 의 CPU 코어 수
    d = B.ROOT / "data/yolo_v10_cache/onnx"
    jobs = [(f, int(f.stem.rsplit("_", 2)[1])) for f in sorted(d.glob("*_int8.onnx"))] + [(files(MODELS[0], 2240)[0], 2240)]
    for f, z in jobs:
        s, h = ort.InferenceSession(str(f), o, providers=["CPUExecutionProvider"]), int(np.ceil(z * 2704 / 4848 / 32) * 32)
        x, t = np.random.default_rng(0).random((1, 3, h, z), np.float32), []
        for _ in range(9):
            a = time.perf_counter()
            s.run(None, {"images": x})
            t.append(time.perf_counter() - a)
        print(f"{f.name} | {z}x{h} | {np.median(t[2:]) * 1000:.0f}ms | {f.stat().st_size / 1e6:.1f}MB", flush=True)


def table():
    ap, G, rows = B.load_ap(), val_truth(), []
    for f in sorted(B.CACHE.glob("lite_*.pkl")):
        name, s = f.stem[5:].rsplit("_", 1)
        rows.append({"모델": name, "입력": int(s), **{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                                                 for k, v in score(pickle.load(open(f, "rb")), G, ap).items()}})
    rows.sort(key=lambda r: (-r["입력"], -r["이물 mAP50-95"]))
    with open(B.ROOT / "reports/jetson_lite_val.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)
    for r in rows:
        print(" | ".join(str(v) for v in r.values()))


if __name__ == "__main__":
    {"size": lambda: size(sys.argv[2:]), "table": table, "train": lambda: train(sys.argv[2:]), "speed": speed,
     "int8": lambda: (int8(sys.argv[2], int(sys.argv[3])), int8_table())}[sys.argv[1]]()
