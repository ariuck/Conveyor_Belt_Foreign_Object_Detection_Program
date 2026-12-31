"""확인 모델을 학습할 때 쓰는 Train 사진의 갈변 예측을 만든다. GPU 필요.

    .venv/bin/python scripts/browning_reference/predict_train.py            → data/yolo_v10_cache/relabel6_train.pkl
    .venv/bin/python scripts/browning_reference/predict_train.py check 2    저장된 예측과 사진 2장을 비교 (파일은 바꾸지 않는다)
"""
import importlib.util
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODELS = [p.stem for n in range(361, 367) for p in (ROOT / "models/history/kimchi_v11").glob(f"exp{n}_*.pt")]


def main():
    from ultralytics.nn.tasks import load_checkpoint
    spec = importlib.util.spec_from_file_location("b56", ROOT / "scripts/56_browning_search_v10.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    out, check = b.CACHE / "relabel6_train.pkl", sys.argv[1:2] == ["check"]
    if out.exists() and not check:
        return print("이미 있음:", out)
    files = sorted((ROOT / "data/yolo_v10/images/train").glob("*.jpg"))
    todo = files[:int(sys.argv[2])] if check else files
    nets = {n: load_checkpoint(str(ROOT / f"models/history/kimchi_v11/{n}.pt"), device="cpu")[0].float().fuse(verbose=False).eval().cuda() for n in MODELS}
    P = {n: [] for n in MODELS}
    for f in todo:
        im = cv2.imread(str(f))
        for n, net in nets.items():
            P[n].append(b.look(net, im, "t1408", ["none"])["none"])
    if not check:
        pickle.dump(([f.stem for f in files], P), open(out, "wb"))
        return print("저장:", out, len(files), "장")
    st, old = pickle.load(open(out, "rb"))
    gap = max(np.abs(x[j] - y[j]).max() if x[j].shape == y[j].shape and len(x[j]) else float(len(x[j]) != len(y[j])) for n in MODELS for x, y in zip(P[n], old[n]) for j in (0, 1))
    print("사진", len(todo), "· 모델", len(MODELS), "· 이름 같음", st[:len(todo)] == [f.stem for f in todo], "· 가장 큰 차이", gap)


if __name__ == "__main__":
    main()
